"""Execute all notebooks without overwriting notebook sources or using private data."""
import argparse
import base64
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import nbformat
import pandas as pd
from nbclient import NotebookClient


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wine-plot", type=Path, help="Optional destination for the verified Wine notebook PNG.")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    with TemporaryDirectory() as tmp:
        path = Path(tmp)
        pd.DataFrame({"feature_a": range(40), "feature_b": ["x", "y", None, "z"] * 10,
                      "Gender": ["F", "M"] * 20}).to_csv(path / "gender_fictional.csv", index=False)
        pd.DataFrame({"text": [f"synthetic {'apple orchard' if i % 2 else 'rail carriage'} item{i}"
                               for i in range(40)],
                      "label": [i % 2 for i in range(40)]}).to_csv(path / "news_fictional.csv", index=False)
        # Intentionally never execute on a user's actual data in this smoke-test path.
        os.environ.update(ML_GENDER_CSV=str(path / "gender_fictional.csv"),
                          ML_NEWS_CSV=str(path / "news_fictional.csv"))
        for file in sorted(root.glob("*/*.ipynb")):
            nb = nbformat.read(file, as_version=4)
            nbformat.validate(nb)
            if file.parent.name.startswith("02-"):
                nb.cells.insert(0, nbformat.v4.new_code_cell("%matplotlib inline"))
            execution = NotebookClient(nb, timeout=120, kernel_name="python3",
                                        resources={"metadata": {"path": str(file.parent)}}).execute()
            print(f"PASS: {file.name}" + (" (synthetic smoke test only)" if file.parent.name[:2] in ("01", "03") else " (bundled benchmark)"))
            if file.parent.name.startswith("02-"):
                plot = next((out["data"]["image/png"] for cell in execution.cells
                             for out in cell.get("outputs", [])
                             if "image/png" in out.get("data", {})), None)
                if plot is None:
                    raise RuntimeError("Wine notebook did not render a chart.")
                if args.wine_plot:
                    args.wine_plot.parent.mkdir(parents=True, exist_ok=True)
                    args.wine_plot.write_bytes(base64.b64decode(plot))
            for cell in execution.cells:
                for output in cell.get("outputs", []):
                    if "text" in output:
                        print(output["text"], end="")


if __name__ == "__main__":
    main()
