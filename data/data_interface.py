import inspect
import importlib
import pickle as pkl
import pytorch_lightning as pl
from torch.utils.data import DataLoader
from torch.utils.data.sampler import WeightedRandomSampler
from os.path import basename
import os

class DInterface(pl.LightningDataModule):

    def __init__(self, 
                 dataset='',
                 **kwargs):
        super().__init__()
        
        self.dataset = dataset
        self.kwargs = kwargs
        self.batch_size = kwargs['batch_size']
        self.num_workers = kwargs['num_workers']
        self.use_train_val_data  = kwargs['use_train_val_data']
        self.excel_file_path  = kwargs['excel_file_path']
        # self.fold  = kwargs['fold']
        self.split_self = kwargs['split_self']
        self.small_sample = kwargs['sample']
        self.save_split = kwargs['work_space'] + '/splited_data'
        self.load_data_module()

    #### 划分数据集 ###
    def setup(self, stage=None):
        # Assign train/val datasets for use in dataloaders
        if self.use_train_val_data:
            print('Use custom training and validation sets !!')
            self.valid_set = self.instancialize(excel_file_path=self.use_train_val_data+'/val_data.xlsx')
    
            self.train_set = self.instancialize(excel_file_path=self.use_train_val_data+'/train_data.xlsx')

        elif  self.excel_file_path:
            if  self.small_sample is not None:
                print('Train with a part of the samples !!!')
                
                self.train_set = self.instancialize(train=True,sample = self.small_sample)
                # print(print('self.train_set',len(self.train_set['edit_effs'])))
                self.valid_set = self.instancialize(train=False,sample = self.small_sample)
        
                # print(print('self.valid_set',len(self.valid_set['edit_effs'])))
                
            elif self.kwargs['kfold'] is not None:
                print('Use five-fold cross-validation !!!')
                self.train_set = self.instancialize(train=True,kfold = self.kwargs['kfold'])
                # print(print('kfold',len(self.train_set['edit_effs'])))
                self.valid_set = self.instancialize(train=False,kfold = self.kwargs['kfold'])
                
            else:
                print('Use custom training and validation sets !!!')
                self.train_set = self.instancialize(split_self  = self.split_self ,train=True)
                # print(print('training',len(self.train_set['edit_effs'])))
                self.valid_set = self.instancialize(split_self  = self.split_self ,train=False)

             
        else:
            self.train_set, self.valid_set = None, None


        if self.kwargs['test_file_path']:
            self.test_set = self.instancialize(excel_file_path=self.kwargs['test_file_path'])
        else:
            self.test_set = None


        if self.kwargs['is_save_splited_data']:
            os.makedirs(self.save_split, exist_ok=True)
            self.train_set.save_data_as_excel(self.save_split + '/train.xlsx')
            self.valid_set.save_data_as_excel(self.save_split + '/val.xlsx')

    def train_dataloader(self):
        return self.train_set.gen_loader(batch_size=self.batch_size, workers=self.num_workers,shuffle=True, drop_last=True)

    def val_dataloader(self):
        return self.valid_set.gen_loader(batch_size=self.batch_size, workers=self.num_workers,shuffle=True, drop_last=True)

    def test_dataloader(self):
        return self.test_set.gen_loader(batch_size=self.batch_size, workers=self.num_workers,shuffle=False, drop_last=False)

    def load_data_module(self):
        name = self.dataset
        # Change the `snake_case.py` file name to `CamelCase` class name.
        # Please always name your model file name as `snake_case.py` and
        # class name corresponding `CamelCase`.
        camel_name = ''.join([i.capitalize() for i in name.split('_')])
        # print('camel_name',camel_name)
        try:
            # 获取camel_name类
            self.data_module = getattr(importlib.import_module(
                '.'+name, package=__package__), camel_name)
            # print('data_module',self.data_module)
        except:
            raise ValueError(
                f'Invalid Dataset File Name or Invalid Class Name data.{name}.{camel_name}')

    def instancialize(self, **other_args):
        """ Instancialize a model using the corresponding parameters
            from self.hparams dictionary. You can also input any args
            to overwrite the corresponding value in self.kwargs.
        """
        # 获取这些值sequence,rev_sequence, Depth ,tokenizer
        class_args = inspect.getargspec(self.data_module.__init__).args[1:]
        
        inkeys = self.kwargs.keys()
        args1 = {}
        for arg in class_args:
            if arg in inkeys:
                args1[arg] = self.kwargs[arg]
        args1.update(other_args)
        # print('input arg',args1)
        return self.data_module(**args1)