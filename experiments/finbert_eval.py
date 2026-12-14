"""Predictions from a pretrained FinBERT checkpoint on the Hugging Face hub."""

_LOADED = {}


def _pick_device(torch):
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


def _load(model_name):
    """Load the tokenizer and model once per checkpoint, so several runs reuse them."""
    if model_name not in _LOADED:
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as error:
            raise SystemExit(
                "FinBERT evaluation needs torch and transformers. "
                "Install them with: pip install torch transformers"
            ) from error

        device = _pick_device(torch)
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(model_name)
        model.to(device)
        model.eval()
        _LOADED[model_name] = (torch, tokenizer, model, device)
    return _LOADED[model_name]


def predict_finbert(texts, model_name="ProsusAI/finbert", batch_size=16, max_length=128):
    """Return one lowercase label per text, in input order.

    Label names come from the checkpoint's own config, so the mapping is never hard-coded.
    """
    torch, tokenizer, model, device = _load(model_name)
    id_to_label = {int(i): name.lower() for i, name in model.config.id2label.items()}

    texts = list(texts)
    predictions = []
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]
            encoded = tokenizer(
                batch, padding=True, truncation=True, max_length=max_length, return_tensors="pt"
            )
            encoded = {key: value.to(device) for key, value in encoded.items()}
            ids = model(**encoded).logits.argmax(dim=-1).tolist()
            predictions.extend(id_to_label[i] for i in ids)
    return predictions
