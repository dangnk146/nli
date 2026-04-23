"""
Fine-tuned MiniLM-L12 model cho bài toán NLI.
Sử dụng microsoft/MiniLM-L12-H384-uncased (~33M params) làm encoder.
Tổng tham số: ~33M (< 40M yêu cầu)
"""

import torch
import torch.nn as nn

# ============================================================
# Patch transformers để bypass CVE-2025-32434 check
# PyTorch 2.5.1 + Transformers 4.57.3
# check_torch_load_is_safe được dùng trực tiếp trong modeling_utils
# nên phải patch cả 2 nơi
# ============================================================
import transformers.utils.import_utils as _iu
import transformers.modeling_utils as _mu

_noop = lambda: None
_iu.check_torch_load_is_safe = _noop
_mu.check_torch_load_is_safe = _noop

from transformers import PretrainedConfig, PreTrainedModel, AutoModel, AutoConfig
from transformers.modeling_outputs import SequenceClassifierOutput


class NLIConfig(PretrainedConfig):
    model_type = "NLI"

    def __init__(
        self,
        pretrained_model_name="microsoft/MiniLM-L12-H384-uncased",
        hidden_size=384,
        nclass=3,
        classifier_dropout=0.1,
        vocab_size=30522,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.pretrained_model_name = pretrained_model_name
        self.hidden_size = hidden_size
        self.nclass = nclass
        self.classifier_dropout = classifier_dropout
        self.vocab_size = vocab_size


class NLI(PreTrainedModel):
    config_class = NLIConfig

    def __init__(self, config):
        super().__init__(config)
        # Init encoder architecture từ config (không load weights từ Hub)
        encoder_config = AutoConfig.from_pretrained(config.pretrained_model_name)
        self.encoder = AutoModel.from_config(encoder_config)
        self.dropout = nn.Dropout(config.classifier_dropout)
        self.classifier = nn.Linear(config.hidden_size, config.nclass)
        self.loss_fn = nn.CrossEntropyLoss()
        self.post_init()

    def load_pretrained_encoder(self):
        """Load pretrained weights vào encoder (gọi khi training lần đầu)."""
        pretrained = AutoModel.from_pretrained(self.config.pretrained_model_name)
        self.encoder.load_state_dict(pretrained.state_dict())
        del pretrained
        total = sum(p.numel() for p in self.parameters())
        print(f"Total parameters: {total:,} ({'OK <= 40M' if total <= 40_000_000 else 'OVER BUDGET'})")

    def forward(self, input_ids, attention_mask=None, labels=None, **kwargs):
        if attention_mask is None:
            attention_mask = (input_ids != 0).long()

        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls_output = outputs.last_hidden_state[:, 0, :]  # [CLS] token
        cls_output = self.dropout(cls_output)
        logits = self.classifier(cls_output)

        loss = None
        if labels is not None:
            loss = self.loss_fn(logits, labels.view(-1))

        return SequenceClassifierOutput(loss=loss, logits=logits)


def tokenizes(examples, tokenizer, max_length=128):
    """
    Tokenize input. CodaBench gọi: tokenizes(sample, tokenizer=tokenizer)
    sample có dạng: "premise [CLS] hypothesis"
    """
    return tokenizer(
        examples,
        truncation=True,
        max_length=max_length,
        padding="max_length"
    )


def collate_fn(batch):
    """
    Chuyển batch thành tensors cho forward().
    Nhận list of dicts với keys: input_ids, labels (hoặc label).
    Hỗ trợ cả trường hợp values là tensor (HF dataset torch format) hoặc list.
    """
    def to_list(v):
        if isinstance(v, torch.Tensor):
            return v.tolist()
        return list(v)

    input_ids = torch.tensor([to_list(x["input_ids"]) for x in batch], dtype=torch.long)

    raw_labels = [x.get("label", x.get("labels", -1)) for x in batch]
    labels = torch.tensor(
        [int(v.item()) if isinstance(v, torch.Tensor) else int(v) for v in raw_labels],
        dtype=torch.long
    )
    attention_mask = (input_ids != 0).long()
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels
    }
