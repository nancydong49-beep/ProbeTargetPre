import inspect
import torch
import os
import importlib
import pytorch_lightning as pl
from scipy.stats import spearmanr
from sklearn.metrics import r2_score
from torch.nn import functional as F
import torch.optim.lr_scheduler as lrs
from sklearn.metrics import ndcg_score
from sklearn.preprocessing import minmax_scale
import numpy as np
from torchmetrics import MeanSquaredError, SpearmanCorrCoef, Accuracy, PearsonCorrCoef
import torch.nn as nn
import pandas as pd
from collections import OrderedDict
class MInterface(pl.LightningModule):
    def __init__(self, output_path = None,**kwargs):
        super().__init__()
        # self.excel_path = output_path
        self.save_hyperparameters()
        self.load_model()
        self.configure_loss()
        self.valid_metrics = nn.ModuleDict(OrderedDict(
                [
                    ('val_mse', MeanSquaredError()),
                    ('val_spearman', SpearmanCorrCoef()),
                    ('val_pearson', PearsonCorrCoef()),
                ]
            ))
        self.test_metrics = nn.ModuleDict(OrderedDict(
                [
                    ('test_mse', MeanSquaredError()),
                    ('test_spearman', SpearmanCorrCoef()),
                    ('test_pearson', PearsonCorrCoef()),
                ]
            ))
        self.save_results_list = []
        
    def forward(self, x1,x2,x3):
        # if torch.cuda.device_count() > 1:
        #     self.model = nn.DataParallel(self.model)
        return self.model(x1,x2,x3)

    def training_step(self, batch, batch_idx):

        # x = batch['input_ids']
        # print(type(x))
        out1 = self(batch['input_ids'],batch['rev_input'],batch['indentity'])

        if self.hparams.loss.lower() == 'pairwise_ranking':
            loss1 = self.loss_function_tr1(out1, batch["label"].view(-1,1))
            loss2 = self.loss_function_tr2(out1, batch["label"].view(-1,1))
            loss = loss1 + loss2
        else:
            # out = self(batch['input_ids'])
            loss = self.loss_function_tr(out1, batch["label"].view(-1,1))
        # del out
        # torch.cuda.empty_cache()
        self.log('loss', loss, on_step=True, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        out1 = self(batch['input_ids'],batch['rev_input'],batch['indentity'])
        if  self.hparams.loss.lower() == 'pairwise_ranking':
            print('use pairwise_ranking loss !!!')
            loss1 = self.loss_function_tr1(out1, batch["label"].view(-1,1))
            loss2 = self.loss_function_tr2(out1, batch["label"].view(-1,1))
            loss = loss1 + 0.3 * loss2
        else:
            loss = self.loss_function_tr(out1, batch["label"].view(-1,1))

        self.log('val_loss', loss, on_step=True, on_epoch=True, prog_bar=True)

        for name, metric in self.valid_metrics.items():

            metric(out1.squeeze(), batch["label"])
            self.log(name, metric, on_epoch=True, prog_bar=True)


    def test_step(self, batch, batch_idx):
        # Here we just reuse the validation_step for testing
        
        pred = self(batch['input_ids'],batch['rev_input'],batch['indentity'])
        y1 = batch["label"]

        result_save = torch.cat((y1.view(-1,1), pred), dim=1)
        # self.seq = x
        self.save_results_list.append(result_save.cpu().numpy())

        for name, metric in self.test_metrics.items():
            # print('pred',pred)
            # print('y1',y1)
            metric(pred.squeeze(1), y1)
            # print('metric',metric(pred, y))
            self.log(name, metric, on_epoch=True, prog_bar=True)
        return {
                "attn": None,
                # "p": p.cpu().numpy() if p is not None else None,
                "y": y1.cpu().numpy(),
                "pred": pred.cpu().numpy(),
                "result": result_save.cpu().numpy()}

    def on_test_epoch_end(self):
        concatenated_result = np.vstack([x for x in self.save_results_list])
      
        save_df = pd.DataFrame(concatenated_result)
        # 设置文件路径
        excel_path = '/home/nancy_dong/project/project/probe_target_pre/results/predictnew/cy/100w'
  
        os.makedirs(excel_path, exist_ok=True)
        print('save test results to:',save_df)
        save_df.to_csv(f'{excel_path}/part_4.txt', sep='\t', index=False)

  
    def on_validation_epoch_end(self):
        # Make the Progress Bar leave there
        self.print('')
    
    def configure_optimizers(self):
        # 定义优化器
        if hasattr(self.hparams, 'weight_decay'):
            weight_decay = self.hparams.weight_decay
        else:
            weight_decay = 0
        optimizer = torch.optim.Adam(
            self.parameters(), lr=self.hparams.lr, weight_decay=weight_decay)
        # 定义学习率
        if self.hparams.lr_scheduler is None:
            return optimizer
        else:
            if self.hparams.lr_scheduler == 'step':
                scheduler = lrs.StepLR(optimizer,
                                       step_size=self.hparams.lr_decay_steps,
                                       gamma=self.hparams.lr_decay_rate)
            elif self.hparams.lr_scheduler == 'cosine':
                scheduler = lrs.CosineAnnealingLR(optimizer,
                                                  T_max=self.hparams.lr_decay_steps,
                                                  eta_min=self.hparams.lr_decay_min_lr)
            else:
                raise ValueError('Invalid lr_scheduler type!')
            return [optimizer], [scheduler]
    
    def compute_metrics(self,predicts, targets,log_metrics=['spearmanr','r_square','rmse']):
        logs = {}
        for metric in log_metrics:
            if metric == 'spearmanr':
                logs[metric] = spearmanr(predicts, targets).statistic
                # print('spearmanr',logs[metric])
            elif metric == 'ndcg':
                std_tgts = minmax_scale(targets, (0, 5), axis=1)
                print(std_tgts)
                targets  = torch.cat(targets)
                print(targets.shape)
                print('predict',predicts.shape)
                logs[metric] = ndcg_score(targets, predicts.squeeze(1))
            elif metric == 'r_square':
                logs[metric] = r2_score(targets, predicts)
            elif metric == 'rmse':
                # print('rmse')
                logs[metric] = np.sqrt(((targets - predicts) ** 2).mean())
                # print(logs[metric])
            else:
                raise ValueError('Unknown metric: ' + metric)
        return logs
    def mixup_loss(self, pred, y_a, y_b, lam):
        """计算MixUp损失"""
        return lam * F.mse_loss(pred, y_a) + (1 - lam) * F.mse_loss(pred, y_b)
    def pairwise_ranking_loss(self, preds, labels, margin=0.1):
        # print('preds.shape',preds)
        diffs_label = labels - labels  # shape: [B, B]
        diffs_pred = preds - preds

        mask_pos = (diffs_label > 1e-4).float()
        mask_neg = (diffs_label < -1e-4).float()

        loss_pos = F.relu(margin - diffs_pred) * mask_pos
        loss_neg = F.relu(margin + diffs_pred) * mask_neg

        loss = (loss_pos.sum() + loss_neg.sum()) / (mask_pos.sum() + mask_neg.sum() + 1e-6)
        return loss
    
    def configure_loss(self):
        loss = self.hparams.loss.lower()
        if loss == 'mse':
            self.loss_function_tr = F.mse_loss
            self.loss_function_val = F.mse_loss
        elif loss == 'l1':
            self.loss_function_tr = F.l1_loss
            self.loss_function_val = F.mse_loss
        elif loss == 'bce':
            self.loss_function_tr = F.binary_cross_entropy
            self.loss_function_val = F.mse_loss
        elif loss == 'mixup':
            self.loss_function_tr =  self.mixup_loss
            self.loss_function_val = F.mse_loss
        elif loss == 'pairwise_ranking':
            self.loss_function_tr2 = self.pairwise_ranking_loss 
            self.loss_function_tr1 = F.mse_loss
            self.loss_function_val2 = self.pairwise_ranking_loss 
            self.loss_function_val1 = F.mse_loss
        else:
            raise ValueError("Invalid Loss Type!")

    def load_model(self):
        name = self.hparams.model_name
        # Change the `snake_case.py` file name to `CamelCase` class name.
        # Please always name your model file name as `snake_case.py` and
        # class name corresponding `CamelCase`.
        camel_name = ''.join([i.capitalize() for i in name.split('_')])
        try:
            Model = getattr(importlib.import_module(
                '.'+name, package=__package__), camel_name)
        except:
            raise ValueError(
                f'Invalid Module File Name or Invalid Class Name {name}.{camel_name}!')
        self.model = self.instancialize(Model)

    def instancialize(self, Model, **other_args):
        """ Instancialize a model using the corresponding parameters
            from self.hparams dictionary. You can also input any args
            to overwrite the corresponding value in self.hparams.
        """
        class_args = inspect.getfullargspec(Model.__init__).args[1:]
        inkeys = self.hparams.keys()
        args1 = {}
        for arg in class_args:
            if arg in inkeys:
                args1[arg] = getattr(self.hparams, arg)
        if 'channels' in class_args:
            args1['channels'] = [self.hparams.hidden_dims] * self.hparams.depth + [self.hparams.output_dims]
        args1.update(other_args)
        return Model(**args1)