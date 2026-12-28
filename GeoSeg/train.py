import argparse
import gc
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pytorch_lightning as pl
import torch
import torch.multiprocessing
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger
from torch import nn

from tools.cfg import py2cfg
from tools.metric import Evaluator

torch.multiprocessing.set_sharing_strategy('file_system')


def seed_everything(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True


def get_args():
    parser = argparse.ArgumentParser()
    arg = parser.add_argument
    arg("-c", "--config_path", type=Path, help="Path to the config.", required=True)
    return parser.parse_args()


class Supervision_Train(pl.LightningModule):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.net = config.net
        self.automatic_optimization = False

        self.trainloss = config.trainloss
        self.valloss = config.valloss
        self.metrics_train = Evaluator(num_class=config.num_classes)
        self.metrics_val = Evaluator(num_class=config.num_classes)

    # used by the TTA wrapper at inference time: model(x, image_id)
    def forward(self, x, mask=None, imagename=None):
        if mask is not None and not isinstance(mask, torch.Tensor):
            imagename = mask
            mask = None
        if mask is None:
            seg_pre = self.net(x, imagename=imagename)
        else:
            seg_pre = self.net(x, mask)
        return seg_pre

    def training_step(self, batch, batch_idx):
        img, mask = batch['img'], batch['gt_semantic_seg']

        prediction = self.net(img, mask)
        loss = self.trainloss(prediction, mask)

        pre_mask = nn.Softmax(dim=1)(prediction)
        pre_mask = pre_mask.argmax(dim=1)
        for i in range(mask.shape[0]):
            self.metrics_train.add_batch(mask[i].cpu().numpy(), pre_mask[i].cpu().numpy())

        opt = self.optimizers(use_pl_optimizer=False)
        self.manual_backward(loss)
        if (batch_idx + 1) % self.config.accumulate_n == 0:
            opt.step()
            opt.zero_grad()
        sch = self.lr_schedulers()
        if self.trainer.is_last_batch:
            sch.step()
        return {"loss": loss}

    def training_epoch_end(self, outputs):
        iou = self.metrics_train.Intersection_over_Union()
        f1 = self.metrics_train.F1()
        # follow the GeoSeg / ISPRS protocol: the last class (Clutter) is excluded from mIoU / F1
        mIoU = np.nanmean(iou[:-1])
        F1 = np.nanmean(f1[:-1])
        OA = np.nanmean(self.metrics_train.OA())
        eval_value = {'mIoU': mIoU, 'F1': F1, 'OA': OA}
        print('train:', eval_value, "\n")

        iou_value = {class_name: value for class_name, value in zip(self.config.classes, iou)}
        print(iou_value, "\n")

        self.metrics_train.reset()
        loss = torch.stack([x["loss"] for x in outputs]).mean()
        log_dict = {"train_loss": loss, 'train_mIoU': mIoU, 'train_F1': F1, 'train_OA': OA}
        self.log_dict(log_dict, prog_bar=True)
        gc.collect()
        torch.cuda.empty_cache()

    def validation_step(self, batch, batch_idx):
        img, mask = batch['img'], batch['gt_semantic_seg']

        prediction = self.forward(img, mask)
        pre_mask = nn.Softmax(dim=1)(prediction).argmax(dim=1)
        for i in range(mask.shape[0]):
            self.metrics_val.add_batch(mask[i].cpu().numpy(), pre_mask[i].cpu().numpy())

        loss_val = self.valloss(prediction, mask)
        return {"loss_val": loss_val}

    def validation_epoch_end(self, outputs):
        iou = self.metrics_val.Intersection_over_Union()
        f1 = self.metrics_val.F1()
        mIoU = np.nanmean(iou[:-1])
        F1 = np.nanmean(f1[:-1])
        OA = np.nanmean(self.metrics_val.OA())
        print('val:', {'mIoU': mIoU, 'F1': F1, 'OA': OA})

        iou_value = {}
        f1_value = {}
        for class_name, class_iou, class_f1 in zip(self.config.classes, iou, f1):
            iou_value["IOU_" + class_name] = class_iou
            f1_value["F1_" + class_name] = class_f1
        print(iou_value)

        self.metrics_val.reset()
        loss = torch.stack([x["loss_val"] for x in outputs]).mean()
        log_dict = {"val_loss": loss, 'val_mIoU': mIoU, 'val_F1': F1, 'val_OA': OA}
        log_dict.update(f1_value)
        log_dict.update(iou_value)
        self.log_dict(log_dict, prog_bar=True)
        gc.collect()
        torch.cuda.empty_cache()

    def configure_optimizers(self):
        return [self.config.optimizer], [self.config.lr_scheduler]

    def train_dataloader(self):
        return self.config.train_loader

    def val_dataloader(self):
        return self.config.val_loader


def main():
    args = get_args()
    config = py2cfg(args.config_path)
    seed_everything(42)

    checkpoint_callback = ModelCheckpoint(save_top_k=config.save_top_k, monitor=config.monitor,
                                          save_last=config.save_last, mode=config.monitor_mode,
                                          dirpath=config.weights_path,
                                          filename=config.weights_name)
    logger = CSVLogger('lightning_logs', name=config.log_name)

    model = Supervision_Train(config)
    if config.pretrained_ckpt_path:
        model = Supervision_Train.load_from_checkpoint(config.pretrained_ckpt_path, config=config, strict=False)

    trainer = pl.Trainer(devices=config.gpus, max_epochs=config.max_epoch, accelerator='gpu',
                         check_val_every_n_epoch=config.check_val_every_n_epoch,
                         callbacks=[checkpoint_callback], strategy=config.strategy,
                         resume_from_checkpoint=config.resume_ckpt_path, logger=logger,
                         progress_bar_refresh_rate=2)
    trainer.fit(model=model)


if __name__ == "__main__":
    main()
