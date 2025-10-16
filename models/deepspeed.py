import torch
import torch.nn as nn
import torch.nn.functional as F
import logging
__all__ = ["Deepspeed"]

class MaskConv(nn.Module):
    """ Masking Convolutional Neural Network """
    def __init__(self, seq_module):
        super(MaskConv, self).__init__()
        self.seq_module = seq_module

    def forward(self, x, lengths):
        for module in self.seq_module:
            x = module(x)
            mask = torch.BoolTensor(x.size()).fill_(0)
            if x.is_cuda:
                mask = mask.cuda()
            for idx, length in enumerate(lengths):
                length = length.item()
                if (mask[idx].size(2) - length) > 0:
                    mask[idx].narrow(dim=2, start=length, length=mask[idx].size(2) - length).fill_(1)
            x = x.masked_fill(mask, 0)
        return x, lengths

class DeepSpeech2(nn.Module):
    def __init__(self, input_dim, num_classes, rnn_hidden_size=512, num_rnn_layers=5, rnn_type=nn.GRU, bidirectional=True):
        super(DeepSpeech2, self).__init__()
        self.num_classes = num_classes

        # Convolutional layers
        conv_layers = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=(41, 11), stride=(2, 2), padding=(20, 5)),
            nn.BatchNorm2d(32),
            nn.Hardtanh(0, 20, inplace=True),
            nn.Conv2d(32, 32, kernel_size=(21, 11), stride=(2, 1), padding=(10, 5)),
            nn.BatchNorm2d(32),
            nn.Hardtanh(0, 20, inplace=True)
        )
        self.conv = MaskConv(conv_layers)

        # Calculate the size of the features after the convolutional layers
        self.rnn_input_size = self._get_rnn_input_size(input_dim)

        # Recurrent layers
        rnns = []
        rnn_input_size = self.rnn_input_size
        for x in range(num_rnn_layers):
            rnns.append(
                rnn_type(rnn_input_size, rnn_hidden_size, 1, bidirectional=bidirectional, batch_first=True)
            )
            rnn_input_size = rnn_hidden_size
            if bidirectional:
                rnn_input_size *= 2 if bidirectional else rnn_hidden_size
        self.rnns = nn.ModuleList(rnns)

        # Fully connected layer
        self.fc = nn.Sequential(
            nn.Linear(rnn_input_size, num_classes)
        )

    def forward(self, x, lengths):
        # x shape: (batch, 1, time, feature)
        x, lengths = self.conv(x, lengths)
        # Change to (batch, feature, time)
        x = x.transpose(1, 2)
        x = x.contiguous()
        # x = x.view(x.size(0), x.size(1), -1)
        batch_size, time, channels, features = x.size()
        if channels * features != self.rnn_input_size:
            raise ValueError(f"The product of channels and features must be {self.rnn_input_size}, but got {channels * features}")

        x = x.view(batch_size, -1, channels * features)
        # Recurrent layers
        for rnn in self.rnns:
            x, _ = rnn(x)

        # Collapse feature dimension
        # x = x.view(batch_size, -1, self.rnn_input_size)
        # x = x.view(x.size(0), x.size(1) * x.size(2))
        x = x.contiguous().view(batch_size, time, -1)
        x = x.view(batch_size, -1)
        # x = self.fc(x)

        return x

    def _get_rnn_input_size(self, input_dim):
        # Simulate the forward pass for the convolutional layers to determine the output size for the RNN input
        batch_size = 1
        seq_len = 64  # Arbitrary sequence length for simulation
        dummy_input = torch.randn(batch_size, 1, seq_len, input_dim)
        dummy_input = dummy_input.to(next(self.parameters()).device)  # Use same device as the model
        input_lengths = torch.full((dummy_input.size(0),),64,dtype=torch.int).cuda(0)
        output, _ = self.conv(dummy_input, input_lengths)
        # logging.info("size {},input dim {}".format(output.size(),input_dim))
        return output.size(3)*output.size(1)  # Feature dimension


def Deepspeed(input_dim, num_classes):
    model = DeepSpeech2(input_dim,num_classes)
    return model