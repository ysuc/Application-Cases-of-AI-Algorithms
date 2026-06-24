#resnet_modul

import torch as t
import torchvision as tv



def resnet_18(num_classes):
	
	model = tv.models.resnet18(pretrained=False)  #决定是否使用预训练参数
	for parma in model.parameters():
		parma.requires_grad = True  #决定是否冻结预训练层,False为冻结预训练层
	model.fc = t.nn.Sequential(
		t.nn.Dropout(p=0.3),
		t.nn.Linear(512,num_classes)
	)
	return(model)