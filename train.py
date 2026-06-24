#CTSR_GAN_main

import torch
import torch.nn.functional as F
import torch.optim as optim
import torchvision as tv
from torch.utils.data import DataLoader

import numpy as np
import argparse
import os
import get_data
import SRGAN_model as SGM
import tool
import psnr
import time
from tqdm import tqdm
import matplotlib.pyplot as plt

from parse_args import parse_args

args = parse_args()

#设置随机数种子
seed = 3407
torch.cuda.manual_seed(seed)

#数据集加载
dataset = get_data.ImgPair(root=args.root,datalist=args.datalist,img_size=args.img_size)

dataloader = DataLoader(dataset,batch_size=args.batch_size,shuffle=False,num_workers=args.num_workers)

#训练函数
def train(args,dataload):
    print("Setting Arguments.. : ", args)
    print("----------------------------------------------------------")

    # 是否使用cuda
    if args.cuda:
        print('use cuda')
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    #获得数据加载器
    dataloader = dataload

    #获取网络模型
    model1 = SGM.G_CNN_keepsize()
    model2 = SGM.D_CNN2()
    model1.to(device).train()
    model2.to(device).train()

    # 使用 tensorboard 可视化训练过程
    if args.tfboard:
        print('use tensorboard')
        from torch.utils.tensorboard import SummaryWriter
        c_time = time.strftime('%Y-%m-%d+%H_%M_%S',time.localtime(time.time()))
        log_path = os.path.join('O:/code_by_chen/SRGAN-main/log',  c_time)
        os.makedirs(log_path, exist_ok=False)
        print(log_path)
        writer = SummaryWriter(log_path)

    #训练保持
    if args.resume is not None:
        print('keep training model: %s' % (args.resume))
        model1.load_state_dict(torch.load(args.resume, map_location=device))
        model2.load_state_dict(torch.load(args.resume, map_location=device))

    #构建训练优化器
    opt1 = torch.optim.Adam([
	{'params': model1.parameters(), 'lr':args.lr1,'betas':args.betas,'eps':args.eps}
	])  #用于优化生成器CNN
    opt2 = torch.optim.Adam([
	{'params': model2.parameters(), 'lr':args.lr2,'betas':args.betas,'eps':args.eps}
	])  #用于优化鉴别器CNN
    max_epoch = args.max_epoch #最大训练epoch

    #设置学习率衰减策略
    StepLR1 = torch.optim.lr_scheduler.StepLR(opt1, step_size=args.lrstep_size1, gamma=args.lrgamma1)
    StepLR2 = torch.optim.lr_scheduler.StepLR(opt2, step_size=args.lrstep_size2, gamma=args.lrgamma2)

    #计算损失函数
    lossg = torch.nn.MSELoss(reduction="mean")
    lossd = torch.nn.CrossEntropyLoss()
    
    #开始训练
    t0 = time.time()  #计时器
    s = 0  #计步器
    for epoch in range(max_epoch):
        DCNN_ACC = []
        print("Epoch {}/{}".format(epoch+1,max_epoch))
        for batch, datas in tqdm(enumerate(dataloader)):
            x,y = datas

            '''a = x[2]
            b = y[2]
            print(a.shape,b.shape)
            a = np.transpose(a, [1, 2, 0])
            b = np.transpose(b, [1, 2, 0])
            plt.imshow(a)
            plt.show()  #显示图片
            plt.imshow(b)
            plt.show()  #显示图片'''  #检测数据标签对齐情况
            
            t= x.numpy().shape[0]  #获取当前batch图像数
            d_y = tool.make_lable(t)
            ant_y = tool.make_ones(t)
            x = x.cuda()
            d_input = model1(x)  #用于生成鉴别器输入，不计算梯度
            g_o = model1(x)
            d_i1,d_i2 = tool.make_D_input(t,d_y.numpy(),d_input.detach().cpu().numpy(),y.cpu().numpy(),256)
            d_o = model2(d_i1.cuda(),d_i2.cuda())
            d_y = torch.Tensor(d_y.numpy()).long().cuda()
            ant_y = torch.Tensor(ant_y.numpy()).long().cuda()
            loss_g = lossg(g_o,y.cuda())
            loss_d = lossd(d_o,d_y)
            loss_ant = lossd(d_o,ant_y)
            loss1 = loss_g + (2 * loss_ant)
            loss2 = loss_d
            #print(loss_g,loss_ant,loss_d)
            opt1.zero_grad()
            opt2.zero_grad()
            tool.back_ward(loss=loss1,opt=opt1)
            StepLR1.step()
            
            if epoch==0 :   #当鉴别器准确率达到95%时停止训练鉴别器
                tool.back_ward(loss=loss2,opt=opt2)
                StepLR2.step()
            else :
                if D_acc < 0.95 :
                    tool.back_ward(loss=loss2,opt=opt2)
                    StepLR2.step()
            
            #计算鉴别器准确率
            _, pre_y_ = torch.max(d_o,1)
            acc = torch.sum(pre_y_ == d_y)
            DCNN_ACC.append(acc.cpu())
            D_acc = np.mean(DCNN_ACC)/t
            

            s = s + t 
            if batch % 5 == 0:
                if args.tfboard:
                    # 绘制损失图像
                    writer.add_scalar('G-CNN loss', loss1.item(), s)
                    writer.add_scalar('D-CNN loss', loss2.item(), s)

        print('D-CNN_acc = {}'.format(D_acc))

        #计算训练过程的PSNR
        PSNR = psnr.psnr1(d_input.detach().cpu().numpy(),y.cpu().numpy(),t)
        print('PSNR = {}'.format(PSNR))


    #保存学习参数
    torch.save(model1.state_dict(), 'O:/code_by_chen/SRGAN-main/pth/G-CNN_24.1.12.pth')
    torch.save(model1.state_dict(), 'O:/code_by_chen/SRGAN-main/pth/D-CNN_24.1.12.pth')

t0 = time.time()
            

if __name__ == "__main__":
    train(args,dataloader)