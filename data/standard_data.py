# 制作数据 dataset



import torch
import os.path as op
import numpy as np
import pandas as pd
import pickle as pkl
import torch.utils.data as data
import random
from torchvision import transforms
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
from collections import Counter
from sklearn.feature_extraction import DictVectorizer
import numpy as np
from transformers import AutoTokenizer
from sklearn.model_selection import KFold
class StandardData(data.Dataset):
    def __init__(self, excel_file_path, Depth ,adapter_model_name,probe,hit,split_self = None,
                 train = None,kfold=None,sample = False,indentity = 'Identity'):

        self.excel_file_path = excel_file_path
        self.train = train
        self.label = Depth
        self.probe = probe
        self.hit = hit
        self.adapter_model_name = adapter_model_name
        self.split_self = split_self
        self.kfold = kfold
        self.sample = sample
        self.indentity = indentity
        self.check_files()
    def split_data(self ,data,indices):
        
        
        # indices = list(range(dataset_size))
        return {key: [data[key][i] for i in indices] for key in data}
    def check_files(self ):
        if 'xlsx' in self.excel_file_path:
            print('Load data from excel file !!!')
            df = pd.read_excel(self.excel_file_path)
        elif 'csv' in self.excel_file_path:
            print('Load data from csv file !!!')
            df = pd.read_csv(self.excel_file_path)
        else:
            print('Load data from txt file !!!')
            df = pd.read_csv(self.excel_file_path, sep='\t')

        df_sample = df

        seqs_probe = df_sample[self.probe].values
        seqs_hit = df_sample[self.hit].values
        edit_effs = df_sample[self.label].values
        indentity = df_sample[self.indentity].values

        self.path_list = {'input_ids':seqs_probe,
                    'rev_input':seqs_hit,
                    'label':edit_effs,
                    'indentity':indentity}
        
        if self.sample is not None:
            # print('self.sample',self.sample)
            dataset_size = len(self.path_list["label"])
            random.seed(200)
            sampled_indices = random.sample(range(dataset_size), self.sample)
            train_indices, val_indices = train_test_split(sampled_indices, test_size=0.3, random_state=42)
            
            self.fl_train = self.split_data(self.path_list, train_indices)
            
            self.fl_val = self.split_data(self.path_list, val_indices)
            self.path_list = self.fl_train if self.train else self.fl_val
            
        if self.split_self :
            print('Currently, data is processed using the method of partitioning......')
            dataset_size = len(self.path_list["label"])  # 假设所有字段长度相同
            indices = list(range(dataset_size))
   
            train_indices, val_indices = train_test_split(indices, test_size=self.split_self, random_state=42 )
            
            self.fl_train = self.split_data(self.path_list, train_indices)
            self.fl_val = self.split_data(self.path_list, val_indices)
            self.path_list = self.fl_train if self.train else self.fl_val
            
        if self.kfold is not None:
            kfold = KFold(n_splits=5, shuffle=True, random_state=42)
            # print(self.path_list)
            for current_fold, (train_idx, val_idx) in enumerate(kfold.split(self.path_list["label"])):
                if current_fold == self.kfold:
                    # 对于当前的折，划分训练集和验证集
                    self.fl_train = self.split_data(self.path_list, train_idx)
                    print('kfold')
                    self.fl_val = self.split_data(self.path_list, val_idx)
                    break
            
            self.path_list = self.fl_train if self.train else self.fl_val
        
        print('Number of samples:', len(self.path_list['label']))
        self.tokenizer = AutoTokenizer.from_pretrained(self.adapter_model_name,trust_remote_code=True)

            

    def __len__(self):
        return len(self.path_list['input_ids'])


    def __getitem__(self, idx):
    

        sequence = self.path_list['input_ids'][idx]
        label = self.path_list['label'][idx]
        indentity = self.path_list['indentity'][idx]
        rev_sequence = self.path_list['rev_input'][idx]
        return {'input_ids': sequence,'rev_input':rev_sequence,
                'label':torch.tensor(label, dtype=torch.float32),
                'indentity':torch.tensor(indentity, dtype=torch.float32)}
    
    
    def collate_fn(self, batch):

        input_ids = [each['input_ids'] for each in batch]
        rev_input = [each['rev_input'] for each in batch]
        # 自定义最小 padding 长度
        # min_pad_len = 128   # 举例，比如至少 padding 到 128

        # # 先算出当前 batch 内的最大长度
        # max_len_in_batch = max(len(x) for x in input_ids)
        # final_pad_len = max(min_pad_len, max_len_in_batch)
        # print('input_ids',input_ids)
        # print('rev_input',rev_input)
        # input_probe = self.tokenizer(input_ids, truncation=True, padding=True,return_tensors = 'pt')["input_ids"]
        # input_target = self.tokenizer(rev_input,truncation=True, padding=True, return_tensors = 'pt')["input_ids"]
        input_probe = self.tokenizer(
                                    input_ids,
                                    truncation=True,
                                    padding='max_length',
                                    max_length=120,
                                    return_tensors='pt'
                                )["input_ids"]
        input_target = self.tokenizer(
                                    rev_input,
                                    truncation=True,
                                    padding='max_length',
                                    max_length=150,
                                    return_tensors='pt'
                                )["input_ids"]
    
    
        p_batch = {
            'input_ids': input_probe,
            'rev_input':input_target,
            'indentity':torch.stack([each['indentity'] for each in batch]),
            'label':torch.stack([each['label'] for each in batch])
        }
        # print('input_ids',p_batch['input_ids'])
        # print('input_ids',p_batch['rev_input'])
        
        return p_batch

    def gen_loader(self, batch_size, shuffle=False, workers=0,drop_last=True):
        return DataLoader(
            dataset=self,
            batch_size=batch_size,
            shuffle=shuffle,
            collate_fn=self.collate_fn,
            num_workers=workers,
            drop_last = drop_last
        )
    
    def save_data_as_excel(self, excel_path):
        # print(self.path_list)
        save_np = np.vstack((self.path_list['input_ids'], self.path_list['rev_input'],self.path_list['label'])).T
        save_df = pd.DataFrame(save_np)
        writer = pd.ExcelWriter(excel_path)
        save_df.to_excel(writer, 'page_1')
        writer.close()
    
