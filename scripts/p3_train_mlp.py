
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "dataset"
MODEL_DIR = ROOT / "checkpoints"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.001

# TODO (Optional):
# Design a domain-specific model for your motion classification task.
class ActionMLP(nn.Module):
    def __init__(self, input_size=30 * 99, num_classes=3):
        super().__init__()

        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        return self.network(x)


class ActionGRU(nn.Module):
    """한 번에 한 프레임의 99개 좌표를 읽고 마지막 상태로 분류한다."""
    def __init__(self, num_classes=3):
        super().__init__()
        self.gru = nn.GRU(input_size=99, hidden_size=64, batch_first=True)
        self.head = nn.Linear(64, num_classes)

    def forward(self, x):
        _, hidden = self.gru(x)
        return self.head(hidden[-1])


MODELS = {"mlp": ActionMLP, "gru": ActionGRU}
LABELS = {"lunge": 0, "pushup": 1, "squat": 2}


def train(kind):
    torch.manual_seed(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print("Device:", device)

    # Load dataset
    X_train = np.load(DATA_DIR / "X_train.npy")
    y_train = np.load(DATA_DIR / "y_train.npy")
    X_val = np.load(DATA_DIR / "X_val.npy")
    y_val = np.load(DATA_DIR / "y_val.npy")

    train_dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long)
    )
    val_dataset = TensorDataset(
        torch.tensor(X_val, dtype=torch.float32),
        torch.tensor(y_val, dtype=torch.long)
    )

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True,
        generator=torch.Generator().manual_seed(42)
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE
    )

    model = MODELS[kind](num_classes=len(LABELS)).to(device)
    print(kind, "parameters:", sum(p.numel() for p in model.parameters()))
    history = []

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_val_acc = -1.0

    for epoch in range(EPOCHS):

        # Training
        model.train()
        train_loss = 0.0
        train_correct = 0

        for X, y in train_loader:
            X, y = X.to(device), y.to(device)

            optimizer.zero_grad()

            logits = model(X)
            loss = criterion(logits, y)

            loss.backward()
            optimizer.step()

            train_loss += loss.item() * len(y)
            train_correct += (
                logits.argmax(dim=1) == y
            ).sum().item()

        # Validation
        model.eval()
        val_loss = 0.0
        val_correct = 0

        with torch.no_grad():
            for X, y in val_loader:
                X, y = X.to(device), y.to(device)

                logits = model(X)
                loss = criterion(logits, y)

                val_loss += loss.item() * len(y)
                val_correct += (
                    logits.argmax(dim=1) == y
                ).sum().item()

        train_loss /= len(train_dataset)
        val_loss /= len(val_dataset)

        train_acc = train_correct / len(train_dataset)
        val_acc = val_correct / len(val_dataset)

        print(
            f"Epoch {epoch + 1:02d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc:.3f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.3f}"
        )

        history.append(dict(epoch=epoch + 1, train_loss=train_loss, train_acc=train_acc,
                            val_loss=val_loss, val_acc=val_acc, val_correct=val_correct,
                            val_total=len(val_dataset)))
        if val_acc > best_val_acc:
            best_val_acc = val_acc

            torch.save(
                model.state_dict(),
                MODEL_DIR / f"best_{kind}.pth"
            )

    (MODEL_DIR / f"{kind}_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    best = max(history, key=lambda row: row["val_acc"])
    print(f"{kind}: best epoch {best['epoch']}, validation windows {best['val_correct']}/{best['val_total']}")
    print(f"Best validation accuracy: {best_val_acc:.3f}")
    return model  # Final epoch, independent of validation checkpoint selection.


def evaluate_videos(kind):
    # p4와 같이 먼저 구간별 확률을 구하고 그 평균으로 영상 하나를 판정한다.
    if __package__:
        from .p2_create_dataset import create_sequences, load_raw_keypoints
    else:
        from p2_create_dataset import create_sequences, load_raw_keypoints
    model = MODELS[kind](num_classes=len(LABELS))
    model.load_state_dict(torch.load(MODEL_DIR / f"best_{kind}.pth",
                                     map_location="cpu", weights_only=True))
    model.eval()
    names = list(LABELS)
    confusion = np.zeros((len(names), len(names)), dtype=int)
    predictions = []
    with torch.no_grad():
        for label, actual in LABELS.items():
            files = sorted((ROOT / "data" / "test_keypoints" / label).glob("*.npz"))
            if not files:
                raise ValueError(f"테스트 영상이 없습니다. {label} 폴더와 p1 --test 실행 여부를 확인하세요.")
            for path in files:
                clips = create_sequences(load_raw_keypoints(path))
                if not clips:
                    raise ValueError(f"영상이 30프레임 미만입니다. {path}")
                x = torch.tensor(np.asarray(clips), dtype=torch.float32)
                probs = model(x).softmax(dim=1).mean(dim=0)
                guess = int(probs.argmax())
                confusion[actual, guess] += 1
                predictions.append(dict(file=path.name, actual=label, prediction=names[guess],
                                        probabilities=probs.tolist(), windows=len(clips)))
                print(path.name, label, "->", names[guess])
    correct, total = int(confusion.trace()), int(confusion.sum())
    print(f"{kind}: test videos {correct}/{total} ({correct / total:.2%})")
    print("Rows=actual, columns=prediction", names, "\n", confusion)
    report = dict(labels=names, correct=correct, total=total, accuracy=correct / total,
                  confusion=confusion.tolist(), predictions=predictions)
    (MODEL_DIR / f"{kind}_test.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["both", "mlp", "gru"], default="both")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--test", action="store_true", help="저장한 모델로 별도 영상만 평가")
    mode.add_argument("--check", action="store_true", help="입출력과 파라미터 수만 확인")
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    if not args.check:
        path = DATA_DIR / "labels.json"
        if not path.exists() or json.loads(path.read_text(encoding="utf-8")) != LABELS:
            raise SystemExit("lunge, pushup, squat 폴더에 영상을 넣고 p1, p2를 먼저 실행하세요.")
    if not args.check and not args.test:
        from p2_create_dataset import build_dataset
        build_dataset()
    for kind in (MODELS if args.model == "both" else [args.model]):
        if args.check:
            model = MODELS[kind](num_classes=len(LABELS))
            output = model(torch.zeros(1, 30, 99))
            print(kind, "parameters", sum(p.numel() for p in model.parameters()),
                  "input (1,30,99) -> logits", tuple(output.shape))
        elif args.test:
            evaluate_videos(kind)
        else:
            train(kind)


if __name__ == "__main__":
    main()
