import re
from typing import Any

import json
from pathlib import Path

import joblib
import requests
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

LABEL_MAP = {"defect": 0, "task": 1, "enhancement": 2}
CLASS_NAMES = ["defect", "task", "enhancement"]
PAD_ID, UNK_ID = 0, 1

BUGZILLA_API_URL = "https://bugzilla.mozilla.org/rest/bug"
SAMPLE_COUNTS = {"defect": 7, "task": 7, "enhancement": 6}
CLOSE_CALL_MARGIN = 0.15  # flag when top-2 probabilities are within 15 pp


def combine_text(summary: str, description: str) -> str:
    return f"{(summary or '').strip()}\n{(description or '').strip()}".strip()


def clean_text(text: str) -> str:
    # Remove automated task log timestamps while keeping diagnostic messages
    text = re.sub(
        r"(?m)^[ \t]*\[task\s+\d{4}-\d{2}-\d{2}T[^\]\n]+\][ \t]*(?:\d{2}:\d{2}:\d{2}[ \t]+)?",
        "",
        text,
    )
    # Replace URLs and email addresses with placeholders (lowercased in normalize_text)
    text = re.sub(r"https?://\S+|www\.\S+", " URL ", text)
    text = re.sub(r"\b[\w.%+-]+@[\w.-]+\.[A-Za-z]{2,}\b", " EMAIL ", text)
    return text


def normalize_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def preprocess_text(summary: str, description: str) -> str:
    # Order matters: TfidfVectorizer uses lowercase=False
    return normalize_text(clean_text(combine_text(summary, description)))


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+|[?!]", text)


def encode(text: str, vocab: dict[str, int], max_len: int) -> torch.Tensor:
    ids = [vocab.get(token, UNK_ID) for token in tokenize(text)[:max_len]]
    return torch.tensor(ids or [UNK_ID], dtype=torch.long)


class BiLSTMClassifier(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        hidden_dim: int,
        num_layers: int,
        dropout: float,
        num_classes: int = 3,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_ID)
        self.lstm = nn.LSTM(
            embed_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim * 4, num_classes)

    def forward(self, ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        embedded = self.dropout(self.embedding(ids))
        packed = pack_padded_sequence(
            embedded, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        output, _ = self.lstm(packed)
        output, _ = pad_packed_sequence(output, batch_first=True)

        positions = torch.arange(output.size(1), device=output.device)
        lengths = lengths.to(output.device)
        mask = (positions[None, :] < lengths[:, None]).unsqueeze(-1)

        mean_pool = (output * mask).sum(dim=1) / lengths[:, None]
        max_pool = output.masked_fill(~mask, float("-inf")).max(dim=1).values
        return self.classifier(self.dropout(torch.cat([mean_pool, max_pool], dim=1)))


def load_logreg_artifact(path: str = "models/firefox_classifier.joblib") -> dict[str, Any]:
    return joblib.load(path)


def load_bilstm_artifact(path: str = "models/firefox_bilstm.pt") -> dict[str, Any]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    cfg = checkpoint["config"]
    vocab = checkpoint["vocab"]
    label_map = checkpoint.get("label_map", LABEL_MAP)

    net = BiLSTMClassifier(
        vocab_size=len(vocab),
        embed_dim=cfg["embed_dim"],
        hidden_dim=cfg["hidden_dim"],
        num_layers=cfg["num_layers"],
        dropout=cfg["dropout"],
        num_classes=len(label_map),
    )
    net.load_state_dict(checkpoint["state_dict"])
    net.eval()

    return {
        "model": net,
        "vocab": vocab,
        "config": cfg,
        "label_map": label_map,
    }


def _format_prediction(
    probs_by_class: dict[str, float],
    close_call_margin: float = CLOSE_CALL_MARGIN,
) -> dict[str, Any]:
    ranked = sorted(probs_by_class.items(), key=lambda item: item[1], reverse=True)
    top_label, top_prob = ranked[0]
    runner_up_label, runner_up_prob = ranked[1]
    margin = top_prob - runner_up_prob

    return {
        "label": top_label,
        "confidence": top_prob,
        "runner_up_label": runner_up_label,
        "runner_up_confidence": runner_up_prob,
        "margin": margin,
        "is_close_call": margin < close_call_margin,
        "probs": probs_by_class,
    }


def predict_logreg(cleaned_text: str, artifact: dict[str, Any]) -> dict[str, Any]:
    id_to_label = {v: k for k, v in artifact["label_map"].items()}
    features = artifact["vectorizer"].transform([cleaned_text])
    proba = artifact["model"].predict_proba(features)[0]
    probs_by_class = {
        id_to_label[int(cls_id)]: float(p)
        for cls_id, p in zip(artifact["model"].classes_, proba)
    }
    return _format_prediction(probs_by_class)


@torch.no_grad()
def predict_bilstm(cleaned_text: str, artifact: dict[str, Any]) -> dict[str, Any]:
    id_to_label = {v: k for k, v in artifact["label_map"].items()}
    ids = encode(cleaned_text, artifact["vocab"], artifact["config"]["max_len"]).unsqueeze(0)
    lengths = torch.tensor([ids.size(1)], dtype=torch.long)

    logits = artifact["model"](ids, lengths)
    proba = torch.softmax(logits, dim=1)[0].cpu().tolist()
    probs_by_class = {id_to_label[idx]: float(p) for idx, p in enumerate(proba)}
    return _format_prediction(probs_by_class)


def _fetch_first_comment(bug_id: int, headers: dict[str, str], timeout: int) -> str:
    try:
        resp = requests.get(
            f"{BUGZILLA_API_URL}/{bug_id}/comment",
            headers=headers,
            timeout=timeout,
        )
        resp.raise_for_status()
        comments = resp.json().get("bugs", {}).get(str(bug_id), {}).get("comments", [])
        return (comments[0].get("text") or "").strip() if comments else ""
    except requests.RequestException:
        return ""


def fetch_latest_samples(
    sample_counts: dict[str, int] = SAMPLE_COUNTS,
    timeout: int = 15,
) -> list[dict[str, Any]]:
    headers = {"User-Agent": "FirefoxIssueClassifierApp/1.0"}
    samples: list[dict[str, Any]] = []

    for issue_type, count in sample_counts.items():
        params = {
            "product": "Firefox",
            "bug_type": issue_type,
            "order": "bug_id DESC",
            "limit": count,
            "include_fields": "id,summary,description,type,creation_time",
        }
        resp = requests.get(BUGZILLA_API_URL, params=params, headers=headers, timeout=timeout)
        resp.raise_for_status()
        bugs = resp.json().get("bugs", [])

        for bug in bugs:
            if "description" in bug:
                desc = (bug.get("description") or "").strip()
            else:
                desc = _fetch_first_comment(bug["id"], headers=headers, timeout=timeout)

            samples.append(
                {
                    "id": bug["id"],
                    "summary": (bug.get("summary") or "").strip(),
                    "description": desc,
                    "type": (bug.get("type") or issue_type).strip().lower(),
                    "creation_time": bug.get("creation_time") or "",
                }
            )

    # Sort newest-first so classes are mixed across buttons 1–20 (no label spoiler by order)
    samples.sort(key=lambda b: b["id"], reverse=True)
    return samples


DEFAULT_FROZEN_PATH = Path("frozen_samples.json")


def load_frozen_samples(
    path: str | Path = DEFAULT_FROZEN_PATH,
) -> tuple[list[dict[str, Any]], str | None]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return raw["samples"], raw.get("captured_at")
