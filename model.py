import torch
import torch.nn as nn
from transformers import (
    PreTrainedModel,
    PretrainedConfig,
    AutoModel,
    AutoConfig,
)
from transformers.modeling_outputs import SequenceClassifierOutput


DEFAULT_ENCODER = "microsoft/MiniLM-L12-H384-uncased"
MAX_LENGTH = 192
PAD_TOKEN_ID = 0  # MiniLM/BERT uses 0 for [PAD]


def collate_fn(batch):
    """Build a forward-ready batch from a list of {input_ids, labels} samples.

    test.py creates `val_set` with only `input_ids` and `labels` columns,
    so we reconstruct `attention_mask` from `input_ids` using the pad id.
    """
    input_ids = torch.tensor([x["input_ids"] for x in batch], dtype=torch.long)
    attention_mask = (input_ids != PAD_TOKEN_ID).long()
    labels = torch.tensor([int(x["labels"]) for x in batch], dtype=torch.long)
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


def tokenizes(examples, tokenizer):
    """Tokenize one concatenated string `"premise [CLS] hypothesis"`.

    test.py joins the two sentences with the literal separator " [CLS] ".
    We split it back so the BERT-style tokenizer can build a proper pair:
        [CLS] premise_tokens [SEP] hypothesis_tokens [SEP]
    """
    parts = examples.split(" [CLS] ", 1)
    if len(parts) == 2:
        premise, hypothesis = parts
    else:
        premise, hypothesis = parts[0], ""

    return tokenizer(
        premise,
        hypothesis,
        truncation=True,
        max_length=MAX_LENGTH,
        padding="max_length",
    )


class NLIConfig(PretrainedConfig):
    model_type = "NLI"

    def __init__(
        self,
        encoder_config=None,
        nclass=3,
        dropout=0.1,
        classifier_hidden_size=384,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.encoder_config = encoder_config or {}
        self.nclass = nclass
        self.dropout = dropout
        self.classifier_hidden_size = classifier_hidden_size
        # Convenience attributes mirrored from the encoder config so the
        # rest of the code (and HF tooling) can read them directly.
        self.vocab_size = self.encoder_config.get("vocab_size", 30522)
        self.hidden_size = self.encoder_config.get("hidden_size", 384)
        self.pad_token_id = self.encoder_config.get("pad_token_id", 0) or 0


class NLI(PreTrainedModel):
    config_class = NLIConfig

    def __init__(self, config):
        super().__init__(config)
        self.config = config

        # Rebuild the encoder architecture purely from the saved config
        # (no network call). Weights will be filled either by
        # `from_encoder` (initial training) or by `from_pretrained`
        # (loading a checkpoint).
        enc_cfg_dict = dict(config.encoder_config) if config.encoder_config else {}
        if enc_cfg_dict:
            model_type = enc_cfg_dict.pop("model_type", "bert")
            encoder_cfg = AutoConfig.for_model(model_type, **enc_cfg_dict)
        else:
            encoder_cfg = AutoConfig.from_pretrained(DEFAULT_ENCODER)
        self.encoder = AutoModel.from_config(encoder_cfg)

        self.dropout = nn.Dropout(config.dropout)
        self.classifier = nn.Sequential(
            nn.Linear(config.hidden_size * 2, config.classifier_hidden_size),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.classifier_hidden_size, config.nclass),
        )
        self.loss_fct = nn.CrossEntropyLoss(ignore_index=-1)
        self.post_init()

    @classmethod
    def from_encoder(
        cls,
        encoder_name=DEFAULT_ENCODER,
        nclass=3,
        dropout=0.1,
        classifier_hidden_size=384,
    ):
        """Build the NLI model with encoder weights downloaded from the Hub.

        Use this once at training time. After `save_pretrained("./MODEL")`,
        reload with `NLI.from_pretrained("./MODEL")` like test.py does.
        """
        # transformers==4.57.3 blocks torch.load(.bin) with torch<2.6 due to CVE.
        # Force safetensors so the code still works with torch==2.5.1.
        encoder = AutoModel.from_pretrained(encoder_name, use_safetensors=True)
        cfg = NLIConfig(
            encoder_config=encoder.config.to_dict(),
            nclass=nclass,
            dropout=dropout,
            classifier_hidden_size=classifier_hidden_size,
        )
        model = cls(cfg)
        model.encoder = encoder  # overwrite the random skeleton
        return model

    def forward(self, input_ids, attention_mask=None, labels=None, **kwargs):
        if attention_mask is None:
            attention_mask = (input_ids != self.config.pad_token_id).long()

        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        # Robust pooling: concat([CLS], masked mean) is usually more stable
        # than using only CLS for NLI sentence-pair classification.
        last_hidden = outputs.last_hidden_state
        cls_vec = last_hidden[:, 0]
        mask = attention_mask.unsqueeze(-1).float()
        mean_vec = (last_hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
        pooled = torch.cat([cls_vec, mean_vec], dim=-1)
        pooled = self.dropout(pooled)
        logits = self.classifier(pooled)

        loss = None
        if labels is not None:
            loss = self.loss_fct(logits, labels)

        return SequenceClassifierOutput(loss=loss, logits=logits)
