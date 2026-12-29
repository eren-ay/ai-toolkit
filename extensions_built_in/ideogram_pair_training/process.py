from pathlib import Path
import sys
from jobs.process.BaseExtensionProcess import BaseExtensionProcess


class PairedProcess(BaseExtensionProcess):
    """Keep the model and prompt cache shared across both training arms."""

    def run(self):
        super().run()
        # The other paired experiment commands use sibling script imports.
        directory = Path(__file__).resolve().parents[2] / "scripts/ideogram_fusion"
        previous = list(sys.path)
        try:
            sys.path.insert(0, str(directory))
            from pair_study import run

            run(
                self.get_conf("expanded_name", required=True),
                self.get_conf("control_name", required=True),
                self.get_conf("validate_only", False),
                self.get_conf("control_only", False),
            )
        finally:
            sys.path[:] = previous
