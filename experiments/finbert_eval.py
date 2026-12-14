"""Predictions from a pretrained FinBERT checkpoint on the Hugging Face hub."""


def predict_finbert(texts, model_name="ProsusAI/finbert", batch_size=16, max_length=128):
    """Return one lowercase label per text using the checkpoint's own label names."""
    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as error:
        raise SystemExit(
            "FinBERT evaluation needs torch and transformers. "
            "Install them with: pip install torch transformers"
        ) from error

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    model.eval()
    id_to_label = {int(i): name.lower() for i, name in model.config.id2label.items()}

    texts = list(texts)
    predictions = []
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]
            encoded = tokenizer(
                batch, padding=True, truncation=True, max_length=max_length, return_tensors="pt"
            )
            ids = model(**encoded).logits.argmax(dim=-1).tolist()
            predictions.extend(id_to_label[i] for i in ids)
    return predictions
