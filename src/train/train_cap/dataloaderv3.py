import numpy as np
from torch.utils.data import Dataset,DataLoader
import torch
class CC2017_Dataset_CAP(torch.utils.data.Dataset):
    def __init__(self, istrain,subj):
        self.subj = subj
        if istrain == True:
            #self.length = 4320
            #self.voxel = torch.load(f'/home/yl/ssd_new/ymh/Datasets/CC2017/NeuroClip/subj0{self.subj}_train_fmri.pt', map_location='cpu')
            #self.target = torch.load(f'/home/yl/ssd_new/ymh/Datasets/CC2017/target/train_Imgtext_embeddings.pt').squeeze(2)
            self.length = 2738
            self.voxel = torch.load(f'/home/yl/ssd_new/ymh/Datasets/HCP/FMRI_data/v4_train_{self.subj}_fMRI.pt', map_location='cpu')
            self.target = torch.load(f'/home/yl/ssd_new/ymh/Datasets/HCP/target/v4_train_all_montext_embeddings.pt')
        else:
            #self.length = 304
            #self.voxel = torch.load(f'/home/yl/ssd_new/ymh/Datasets/CC2017/NeuroClip/subj0{self.subj}_test_fmri.pt', map_location='cpu')
            #self.voxel = voxel_test = torch.mean(self.voxel, dim = 1).unsqueeze(1)
            #self.target = torch.load(f'/home/yl/ssd_new/ymh/Datasets/HCP/target/test_imgtext_embeddings.pt')
            self.length = 1200
            self.voxel = torch.load(f'/home/yl/ssd_new/ymh/Datasets/CC2017/processed_fmri/ablated_test/subj01_test_fmri_LowLevel_Visual.pt', map_location='cpu')
            self.voxel = torch.mean(self.voxel, dim = 1).unsqueeze(1)
            print(self.voxel.shape)
            self.target = torch.load(f'/home/yl/ssd_new/ymh/Datasets/CC2017/target/test_Montext_embeddings.pt')


    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        return self.voxel[idx], self.target[idx]
    
def get_dataloader(batch_size, subj,istrain = True):
    if istrain:
        train_dataset = CC2017_Dataset_CAP(True,subj)
        train_dl = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0, drop_last=False)
        return train_dl
    else:
        test_dataset = CC2017_Dataset_CAP(False,subj)
        test_dl = torch.utils.data.DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0, drop_last=False)
        return test_dl