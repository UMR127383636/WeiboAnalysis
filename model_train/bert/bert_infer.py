"""BERT R-Drop 六分类推理，保留原 BERT 兼容接口。"""
import argparse
import json
from functools import lru_cache
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

LABELS = ('angry', 'fear', 'happy', 'neutral', 'sad', 'surprise')
MODEL_DIR = Path(__file__).resolve().parent / 'save_model' / 'bert_rdrop10_s42'


class EmotionPredictor:
    def __init__(self, model_dir=MODEL_DIR, device=None):
        model_dir = Path(model_dir)
        if not model_dir.is_dir():
            raise FileNotFoundError(f'模型目录不存在: {model_dir}')
        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_dir, local_files_only=True, use_safetensors=True
        ).to(self.device).eval()
        config = self.model.config
        if tuple(config.id2label[i] for i in range(config.num_labels)) != LABELS:
            raise ValueError('模型标签顺序与项目约定不一致')
        inference_config = model_dir / "inference_config.json"
        self.max_length = int(json.loads(inference_config.read_text(encoding="utf-8-sig"))["max_length"]) if inference_config.exists() else int(getattr(config, "weibo_max_length", 128))
        if not 2 <= self.max_length <= config.max_position_embeddings:
            raise ValueError('模型最大输入长度配置无效')

    def encode(self, texts):
        encoded = self.tokenizer(list(texts), add_special_tokens=True,
                                 truncation=False, padding=False)
        items = []
        for i, ids in enumerate(encoded['input_ids']):
            item = {k: v[i][:self.max_length] for k, v in encoded.items()}
            if len(ids) > self.max_length:
                item['input_ids'][-1] = self.tokenizer.sep_token_id
            items.append(item)
        return self.tokenizer.pad(items, padding=True, pad_to_multiple_of=8,
                                  return_tensors='pt')

    def predict_batch(self, texts, batch_size=8):
        if isinstance(texts, str):
            raise TypeError('请传入文本列表，单条文本使用 predict_one')
        if not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError('batch_size 必须为正整数')
        texts = list(texts)
        for i, text in enumerate(texts):
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f'第 {i + 1} 条文本为空或不是字符串')
        batch_size = min(batch_size, 16)
        results = []
        with torch.inference_mode():
            for start in range(0, len(texts), batch_size):
                chunk = texts[start:start + batch_size]
                inputs = self.encode(chunk)
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                with torch.autocast(device_type=self.device.type, dtype=torch.float16,
                                    enabled=self.device.type == 'cuda'):
                    logits = self.model(**inputs).logits
                probs = logits.float().softmax(dim=-1).cpu().tolist()
                for text, p in zip(chunk, probs):
                    i = max(range(len(LABELS)), key=p.__getitem__)
                    row = {'text': text, 'pred_label': LABELS[i], 'score': p[i]}
                    row.update({f'p_{label}': v for label, v in zip(LABELS, p)})
                    results.append(row)
        return results

    def predict_one(self, text):
        return self.predict_batch([text])[0]


@lru_cache(maxsize=2)
def _get_predictor(model_dir, device):
    return EmotionPredictor(model_dir, device)


def predict_batch(texts, batch_size=8, *, model_dir=MODEL_DIR, device=None):
    """输入已清洗的文本列表，按原顺序返回标签、最大概率与六类概率。"""
    return _get_predictor(str(Path(model_dir).resolve()), device).predict_batch(texts, batch_size)


def predict_one(text, *, model_dir=MODEL_DIR, device=None):
    return predict_batch([text], model_dir=model_dir, device=device)[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', type=Path, default=MODEL_DIR)
    parser.add_argument('--device', choices=['cpu', 'cuda'])
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--input', type=Path, help='已清洗的 CSV 文件')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--text-column', default='content')
    parser.add_argument('--limit', type=int, help='仅预测前 N 条，用于联调')
    args = parser.parse_args()
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        parser.error('batch-size 和 limit 必须为正整数')
    if bool(args.input) != bool(args.output):
        parser.error('--input 与 --output 必须同时指定')
    if args.input:
        import pandas as pd
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        from model_train.prediction_schema import PREDICTION_COLUMNS, attach_predictions
        if args.output.exists():
            parser.error(f'输出文件已存在: {args.output}')
        df = pd.read_csv(args.input, dtype=str, keep_default_na=False, nrows=args.limit)
        if args.text_column not in df:
            parser.error(f'缺少文本列: {args.text_column}；现有列: {list(df.columns)}')
        if args.text_column.startswith('tokens'):
            parser.error('BERT 需要正文，而不是已分词的 tokens 列')
        if df.empty:
            parser.error('输入 CSV 没有数据')
        if set(PREDICTION_COLUMNS) & set(df.columns):
            parser.error('输入 CSV 已包含预测字段，请使用未预测的清洗数据')
        rows = predict_batch(df[args.text_column].tolist(), args.batch_size,
                             model_dir=args.model_dir, device=args.device)
        df = attach_predictions(df, [
            {"label": row["pred_label"], "confidence": row["score"],
             "probabilities": {label: row[f"p_{label}"] for label in LABELS}}
            for row in rows
        ], text_col=args.text_column)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.output, index=False, encoding='utf-8-sig')
        print(f'预测完成: {len(df)} 条，输出: {args.output}')
    else:
        texts = ['终于可以恢复正常生活了！', '真的很担心家人的安全。', '今天公布了最新疫情数据。']
        rows = predict_batch(texts, args.batch_size, model_dir=args.model_dir, device=args.device)
        print(json.dumps(rows, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
