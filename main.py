import os
import pytorch_lightning as pl
from argparse import ArgumentParser
import argparse
from pytorch_lightning import Trainer
from pytorch_lightning import Trainer
import pytorch_lightning.callbacks as plc
from pytorch_lightning.loggers import TensorBoardLogger
from model import MInterface
from data import DInterface
from utils import load_model_path_by_args


def load_callbacks():
    callbacks = []
    # all log is recoard
    # callbacks.append(plc.EarlyStopping(
    #     monitor='val_loss',
    #     mode='min',
    #     patience=20,
    #     min_delta=0.001
    # ))

    # callbacks.append(plc.ModelCheckpoint(
    #     monitor='rel_val_spearman',
    #     dirpath=args.checkpoint_dir,
    #     filename='Deph-best-{epoch}-{rel_val_spearman:.4f}',
    #     save_top_k=10,
    #     mode='max',
    #     save_last=True
    # ))
    callbacks.append(plc.ModelCheckpoint(
        monitor='val_spearman',
        dirpath=args.checkpoint_dir,
        filename='Deph-best-{epoch}-{val_spearman:.4f}',
        save_top_k=10,
        mode='max',
        save_last=True
    ))

    if args.lr_scheduler:
        callbacks.append(plc.LearningRateMonitor(
            logging_interval='epoch'))
    return callbacks


def main(args):
    pl.seed_everything(args.seed)
    # load_path = load_model_path_by_args(args)
    # print('load_path:', load_path)
    data_module = DInterface(**vars(args))

    # if load_path is None:
    #     model = MInterface(**vars(args))
    # else:
    #     model = MInterface(**vars(args))
    #     # lit_module = model.load_from_checkpoint(args.load_path)
    #     args.ckpt_path = load_path

    if args.load_path is None:

        lit_module = MInterface(**vars(args))
    else:
        model = MInterface(**vars(args))
        lit_module = model.load_from_checkpoint(args.load_path)

    args.callbacks = load_callbacks()

    
    logger = TensorBoardLogger(save_dir=args.work_space,
                                name='my_model')

    trainer = Trainer.from_argparse_args(args,
                                         check_val_every_n_epoch=1,
                                        #  accelerator='ddp', 
                                        # gpus=8, 
                                        accelerator='cuda' ,
                                        max_epochs=args.epoch,
                                        enable_progress_bar=True,
                                        log_every_n_steps=1,
                                        callbacks=args.callbacks,
                                        gradient_clip_val=5,
                                        default_root_dir=args.work_space,
                                        logger=logger,
                                        devices=[4]
                                        # strategy='ddp',
                                        # accumulate_grad_batches = 8,
                                        # precision=16
                                        
                                  
                         )
    # if args.ckpt_path is not None:
    #     trainer.fit(model, data_module, ckpt_path=args.ckpt_path)
    # else:
    trainer.fit(lit_module, data_module)


if __name__ == '__main__':
    parser = ArgumentParser()

    # Basic Training Control
    parser.add_argument('--batch_size', default=16, type=int)
    parser.add_argument('--epoch', default=500, type=int)
    parser.add_argument('--num_workers', default=0, type=int)
    parser.add_argument('--seed', default=42, type=int)
    parser.add_argument('--lr', default=1e-5, type=float)

    # LR Scheduler
    parser.add_argument('--lr_scheduler', choices=['step', 'cosine'], type=str)
    parser.add_argument('--lr_decay_steps', default=20, type=int)
    parser.add_argument('--lr_decay_rate', default=0.5, type=float)
    parser.add_argument('--lr_decay_min_lr', default=2e-5, type=float)

    # Restart Control
    parser.add_argument('--load_best', action='store_true')
    parser.add_argument('--load_path', default=None, type=str)
    parser.add_argument('--load_ver', default=None, type=str)
    parser.add_argument('--load_v_num', default=None, type=int)

    # Training Info  Depth2
    parser.add_argument('--kfold',  default=None, type=int)
    parser.add_argument('--split_self',  default=None, type=float)
    parser.add_argument('--sample',  default=None, type=int)
    parser.add_argument('--use_train_val_data', default=None, type=str)
    parser.add_argument('--test_file_path', default=None, type=str)
    parser.add_argument('--is_save_splited_data', default=False, type=str)
    parser.add_argument('--dataset', default='standard_data', type=str)
    parser.add_argument('--adapter_model_name', default=None, type=str)
    parser.add_argument('--work_space', default=None, type=str)
    parser.add_argument('--checkpoint_dir', default=None, type=str)
    parser.add_argument('--excel_file_path', default=None, type=str)
    parser.add_argument('--probe', default='text', type=str)
    parser.add_argument('--hit', default='rev_text', type=str)
    parser.add_argument('--indentity', default='Identity', type=str)
    parser.add_argument('--Depth', default='Depth_log', type=str)
    parser.add_argument('--model_name', default='simple_net', type=str)
    parser.add_argument('--encoding', default=None, type=str)
    parser.add_argument('--loss', default='mse', type=str)
    parser.add_argument('--weight_decay', default=1e-5, type=float)
    parser.add_argument('--no_augment', action='store_true')
    
    
    # alpha
    # Model Hyperparameters
    # parser.add_argument('--hid', default=64, type=int)
    parser.add_argument('--alpha', default=None, type=int)
    parser.add_argument('--in_channels', default=320, type=int)
    parser.add_argument('--layer_num', default=5, type=int)
    parser.add_argument('--feature_dim',default=320,type=int )
    parser.add_argument('--hidden_dims', default=64, type=int)
    parser.add_argument('--output_dims', default=320, type=int)
    parser.add_argument('--depth', default=5, type=int)
    parser.add_argument('--vocab_size', default=78, type=int)

    # Other
    parser.add_argument('--aug_prob', default=0.5, type=float)

    # Add pytorch lightning's args to parser as a group.
    parser = Trainer.add_argparse_args(parser)

    # parser.set_defaults(max_epochs=100)

    args = parser.parse_args()


    main(args)