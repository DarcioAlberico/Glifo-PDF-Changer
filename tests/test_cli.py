import fitz

from app.cli import main


def test_cli_inspect_returns_success(tmp_path, capsys):
    input_pdf = tmp_path / "input.pdf"
    document = fitz.open()
    document.new_page(width=100, height=100)
    document.save(str(input_pdf))
    document.close()

    exit_code = main(["inspect", str(input_pdf)])
    output = capsys.readouterr().out

    assert exit_code == 0
    assert '"page_count": 1' in output


def test_cli_train_classifier_delegates_to_training(monkeypatch, tmp_path, capsys):
    calls = {}

    def fake_train_classifier(**kwargs):
        calls.update(kwargs)
        return {
            "output_path": kwargs["output_path"],
            "class_names": ["king", "queen"],
            "best_val_accuracy": 0.75,
            "history": [],
        }

    monkeypatch.setattr("app.cli.train_classifier", fake_train_classifier)

    output = tmp_path / "model.pt"
    exit_code = main(
        [
            "train-classifier",
            "--crops-dir",
            "data/crops",
            "--output",
            str(output),
            "--epochs",
            "3",
            "--batch-size",
            "8",
            "--device",
            "cpu",
        ]
    )
    printed = capsys.readouterr().out

    assert exit_code == 0
    assert calls["crops_dir"] == "data/crops"
    assert calls["output_path"] == str(output)
    assert calls["epochs"] == 3
    assert calls["batch_size"] == 8
    assert calls["device_name"] == "cpu"
    assert '"best_val_accuracy": 0.75' in printed
