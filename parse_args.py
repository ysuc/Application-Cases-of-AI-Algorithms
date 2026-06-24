#parse_args

import argparse

def parse_args():  #超参设置
    parser = argparse.ArgumentParser(description='CTSR GAN')
    # 基本参数
    parser.add_argument('--cuda', action='store_true', default=True,
                        help='use cuda.')
    parser.add_argument('--tfboard', action='store_true', default=True,
                        help='use tensorboard')
    parser.add_argument('--eval_epoch', type=int,
                            default=10, help='interval between evaluations')
    parser.add_argument('--save_folder', default='weights/', type=str, 
                        help='Gamma update for Adam')
    parser.add_argument('--num_workers', default=0, type=int, 
                        help='Number of workers used in dataloading')
    parser.add_argument('--img_size', type=int, default=256,
                        help='the input img size')
    parser.add_argument('--img_num', type=int, default=25,
                        help='the input img num')

    # 训练配置
    parser.add_argument('-bs', '--batch_size', default=10, type=int, 
                        help='Batch size for training')
    parser.add_argument('-accu', '--accumulate', default=1, type=int, 
                        help='gradient accumulate.')
    parser.add_argument('--start_epoch', type=int, default=0,
                        help='start epoch to train')
    parser.add_argument('-r', '--resume', default=None, type=str, 
                        help='keep training')                  
    parser.add_argument('--max_epoch', type=int, default=300,
                        help='The upper bound of warm-up')
    parser.add_argument('--lrstep_size1', type=int, default=20, 
                        help='lr step1 to decay')
    parser.add_argument('--lrgamma1', type=int, default=0.90, 
                        help='lr gamma1 to decay')
    parser.add_argument('--lrstep_size2', type=int, default=250, 
                        help='lr step2 to decay')
    parser.add_argument('--lrgamma2', type=int, default=0.90, 
                        help='lr gamma2 to decay')

    # 优化器参数
    parser.add_argument('--lr1', default=1e-2, type=float, 
                        help='initial learning rate of G-CNN')
    parser.add_argument('--lr2', default=1e-3, type=float, 
                        help='initial learning rate of D-CNN')
    parser.add_argument('--betas', default=(0.9,0.999), type=float, 
                        help='betas value for optim')
    parser.add_argument('--eps', default=1e-08, type=float, 
                        help='Weight decay for Adam')
    parser.add_argument('--weight_decay', default=0, type=float, 
                        help='weight_decay update for Adam')

    # 数据集参数
    parser.add_argument('--root', default='*替换为数据集绝对路径*',
                        help='data dir')
    parser.add_argument('--datalist',default=["LR","HR"],
                        help='the img lable')

    return parser.parse_args()