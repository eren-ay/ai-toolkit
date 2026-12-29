"""Ostris process for the local, fully paired Ideogram experiment."""

from toolkit.extension import Extension


class PairTraining(Extension):
    uid = "ideogram46_paired_pilot"
    name = "Ideogram 4.6 paired LoRA comparison"

    @classmethod
    def get_process(cls):
        from .process import PairedProcess

        return PairedProcess


AI_TOOLKIT_EXTENSIONS = [PairTraining]
