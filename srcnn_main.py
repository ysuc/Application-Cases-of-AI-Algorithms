#other_net

import torch
from torch.utils.data import DataLoader

import os
os.environ['OPENCL_VENDOR_PATH'] = ''

import get_data
import psnr
import time
from tqdm import tqdm
import tool
from SRCNN import SRCNN_4x as M

from parse_args import parse_args

args = parse_args()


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
    model1 = M(num_channels=3, upscale_factor=4)
    model1.to(device).train()

    # 使用 tensorboard 可视化训练过程
    if args.tfboard:
        print('use tensorboard')
        from torch.utils.tensorboard import SummaryWriter
        c_time = time.strftime('%Y-%m-%d+%H_%M_%S',time.localtime(time.time()))
        log_path = os.path.join('D:/_陈昊哲的桌面/3D打印点阵缺陷相关/代码/SRGAN-main/log',  c_time)
        os.makedirs(log_path, exist_ok=False)
        print(log_path)
        writer = SummaryWriter(log_path)

    #训练保持
    if args.resume is not None:
        print('keep training model: %s' % (args.resume))
        model1.load_state_dict(torch.load(args.resume, map_location=device))

    #构建训练优化器
    opt1 = torch.optim.Adam([
	{'params': model1.parameters(), 'lr':args.lr1,'betas':args.betas,'eps':args.eps}
	])  #用于优化生成器CNN

    max_epoch = args.max_epoch #最大训练epoch

    #设置学习率衰减策略
    StepLR1 = torch.optim.lr_scheduler.StepLR(opt1, step_size=args.lrstep_size1, gamma=args.lrgamma1)

    #计算损失函数
    lossg = torch.nn.MSELoss(reduction="mean")
    
    #开始训练
    t0 = time.time()  #计时器
    s = 0  #计步器
    for epoch in range(max_epoch):
        DCNN_ACC = []
        print("Epoch {}/{}".format(epoch+1,max_epoch))
        for batch, datas in tqdm(enumerate(dataloader)):
            x,y = datas
            
            t= x.numpy().shape[0]  #获取当前batch图像数

            x = x.cuda()
            d_input = model1(x)  #用于生成鉴别器输入，不计算梯度
            g_o = model1(x)
            loss1 = lossg(g_o,y.cuda())
            #print(loss_g,loss_ant,loss_d)
            opt1.zero_grad()
            tool.back_ward(loss=loss1,opt=opt1)
            StepLR1.step()
            s = s + t 

        #计算训练过程的PSNR
        PSNR = psnr.psnr1(d_input.detach().cpu().numpy(),y.cpu().numpy(),t)
        loss = loss1.detach().cpu().numpy()
        print('PSNR = {}, Loss = {}'.format(PSNR, loss))


    #保存学习参数
    torch.save(model1.state_dict(), '*替换为参数保存路径*')

t0 = time.time()
            

if __name__ == "__main__":
    train(args,dataloader)