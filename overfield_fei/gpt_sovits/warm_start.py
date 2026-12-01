"""Entry point for five additional epochs from the Fei GPT-e15 inference weights."""

import argparse

import s1_train
from AR.data.bucket_sampler import DistributedBucketSampler


class ContinuedGPT(s1_train.Text2SemanticLightningModule):
    def configure_optimizers(self):
        configured = super().configure_optimizers()
        scheduler = configured["lr_scheduler"]["scheduler"]
        scheduler._current_step = self.config["continuation"]["parent_updates"]
        scheduler.step()
        if any(group["lr"] != 0.002 for group in configured["optimizer"].param_groups):
            raise ValueError("Unexpected continuation learning rate")
        return configured


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_file", required=True)
    args = parser.parse_args()
    offset = s1_train.load_yaml_config(args.config_file)["continuation"][
        "sampler_epoch_offset"
    ]
    set_epoch = DistributedBucketSampler.set_epoch

    def continue_epoch(self, epoch):
        return set_epoch(self, epoch + offset)

    DistributedBucketSampler.set_epoch = continue_epoch
    s1_train.Text2SemanticLightningModule = ContinuedGPT
    s1_train.main(args)
