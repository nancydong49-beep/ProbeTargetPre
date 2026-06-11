import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from transformers import AutoModel
from utils import trunc_normal_



class CNNBlock(nn.Module):
    def __init__(self, input_dim, num_filters=[512,128,64], kernel_size=[5,5,5]):
        super(CNNBlock, self).__init__()
        in_ch = [input_dim] + num_filters
        kernels = kernel_size
        self.conv1 = nn.Conv1d(in_channels=in_ch[0], out_channels=in_ch[1], kernel_size=kernels[0])
        self.bn1 = nn.BatchNorm1d(in_ch[1])
        self.conv2 = nn.Conv1d(in_channels=in_ch[1], out_channels=in_ch[2], kernel_size=kernels[1])
        self.bn2 = nn.BatchNorm1d(in_ch[2])
        self.conv3 = nn.Conv1d(in_channels=in_ch[2], out_channels=in_ch[3], kernel_size=kernels[2])
        self.bn3 = nn.BatchNorm1d(in_ch[3])

    def forward(self, v):
        v = v.transpose(2, 1)
        v = self.bn1(F.relu(self.conv1(v)))
        v = self.bn2(F.relu(self.conv2(v)))
        v = self.bn3(F.relu(self.conv3(v)))
  
        v = v.mean(-1)

        return v
        


class MLPDecoder(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, binary=1):
        super(MLPDecoder, self).__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.bn2 = nn.BatchNorm1d(hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, out_dim)
        self.bn3 = nn.BatchNorm1d(out_dim)
        self.fc4 = nn.Linear(out_dim, binary)

    def forward(self, x):
        x = self.bn1(F.relu(self.fc1(x)))
        x = self.bn2(F.relu(self.fc2(x)))
        x = self.bn3(F.relu(self.fc3(x)))
        x = self.fc4(x)
        return x
    
class SimpleNet(pl.LightningModule):
    
    def __init__(self, adapter_model_name,embedding_dim=768,cnn_out_dim=128,alpha=64,attn_dim=128,
                 latent_dim = 64,embed_dim = 640):
    
        super(SimpleNet,self).__init__()
        # 嵌入DNA模型
        self.alpha = alpha
        self.model_probe = AutoModel.from_pretrained(adapter_model_name, trust_remote_code=True)
        self.model_target = AutoModel.from_pretrained(adapter_model_name, trust_remote_code=True)


        self.cnn1 = CNNBlock(input_dim=embedding_dim)
        self.cnn2 = CNNBlock(input_dim=embedding_dim)
        

        self.fused_dim =5 * 64


        self.eff_encoder = nn.Sequential(
                            nn.Linear(1, embed_dim//4),
                            nn.LeakyReLU(),
                            nn.Linear(embed_dim//4, embed_dim//2),
                            nn.LeakyReLU(),
                            nn.Linear(embed_dim//2, embed_dim),
                            nn.LeakyReLU())
        self.eff_mu = nn.Linear(embed_dim, latent_dim)

        self.mlp = MLPDecoder(
            in_dim = self.fused_dim,
            hidden_dim = 128,
            out_dim = 64)

        self.apply(self._init_weights)
    
    def _init_weights(self, m):
 
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv1d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
        elif isinstance(m, nn.BatchNorm1d):
            nn.init.constant_(m.weight, 1.)
            nn.init.constant_(m.bias, 0.)
        
    def efficiency_encode(self, input) :
        """
        Encodes the efficiency by passing through the efficiency encoder network
        and returns the latent codes.
        :param input: (Tensor) Input tensor to encoder [N x L]
        :return: (Tensor) List of latent codes
        """
   
        result = self.eff_encoder(input)
        mu = self.eff_mu(result)
        
        return mu
            
    def forward(self, input_probe,input_target,indentity_mu):
       
        input_probe = self.model_probe(input_probe)[0] # [1, sequence_length, 768]

        input_target = self.model_target(input_target)[0] # [1, sequence_length, 768]

        probe_embedding = self.cnn1(input_probe)   # [B, C]

        target_embedding  = self.cnn2(input_target)  
       
        indentity_mu = self.efficiency_encode(indentity_mu.float().unsqueeze(-1))

        fused = torch.cat([probe_embedding,
                            target_embedding,
                            torch.abs(probe_embedding - target_embedding),
                            probe_embedding * target_embedding,
                            indentity_mu
                            ], dim=-1)  # [B, 4*C]

        feats = self.mlp(fused)    


        return feats

