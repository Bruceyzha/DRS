import torch
import numpy as np
import time
import random
import logging
from models import *
import pynvml
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset
from torch.nn.utils.rnn import pad_sequence
_PROMPT_DATA = None 
_TOKENIZER_CACHE = {}
def _get_tokenizer(model_name: str):
    if model_name not in _TOKENIZER_CACHE:
        _TOKENIZER_CACHE[model_name] = AutoTokenizer.from_pretrained(
            model_name, trust_remote_code=True  # required for Qwen
        )
    return _TOKENIZER_CACHE[model_name]

def generate_input(model_type,batch_size = 1):
    tensor = None
    if model_type == 0:
        length = 32
        tensor = torch.randint(batch_size, 522, (1, length))
    elif model_type == 1:
        tensor = torch.randn(batch_size, 3, 224, 224)
    elif model_type == 2:
        tensor = torch.randn(batch_size,3,32,32)
    elif model_type == 3:
        length = 64
        tensor = torch.randn(batch_size,1,length,80)
    elif model_type == 4:
        vocab_size = 151936 
        seq_len = 128
        tensor = torch.randint(
            low=0,
            high=vocab_size,
            size=(batch_size, seq_len),
            dtype=torch.long  
        )
    elif model_type == 5:
        tensor = torch.randn(batch_size, 3, 224, 224)
    else:
        raise ValueError(f"Unsupported model_type {model_type}")
    return tensor

def get_model(model_type):
    if model_type == 0:
        model = Bert_base().cuda(0)
        return model.eval()
    elif model_type == 1:
        model = ResNet50(num_classes=1000).cuda(0)
        return model.eval()
    elif model_type == 2:
        model = mobilenet_v2(num_classes=10).cuda(0)
        return model.eval()
    elif model_type == 3:
        model = Deepspeed(num_classes=10,input_dim=80).cuda(0)
        return model.eval()
    elif model_type == 4:                      
        model_name = "Qwen/Qwen2.5-3B"
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            trust_remote_code=True
        ).cuda(0)
        model.eval()
        return model
    elif model_type == 5: 
        from transformers import AutoModelForImageClassification
        model_name = "google/vit-base-patch16-224"
        model = AutoModelForImageClassification.from_pretrained(
            model_name
        ).cuda(0)
        model.eval()
        return model
    else:
        return None

def forward_prop(model,model_type,input_tensor,max_mem,handle):
    output = None
    input_tensor = input_tensor.cuda(0)
    logging.info("model execution")
    while True:
        if pynvml.nvmlDeviceGetMemoryInfo(handle).free > max_mem:
            if model_type == 3:
                input_lengths = torch.full((input_tensor.size(0),),64,dtype=torch.int)
                with torch.no_grad():
                    output = model(input_tensor,input_lengths)
            elif model_type == 4:
                with torch.no_grad():
                    _ = model.generate(
                        input_tensor,
                        max_new_tokens=32,   
                        do_sample=False
                    )
            else:
                with torch.no_grad():
                    output = model(input_tensor)
            break
    torch.cuda.synchronize()
    del input_tensor
    del output
    torch.cuda.empty_cache()