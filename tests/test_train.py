from itertools import chain

import pytest
from torch.optim import SGD

from wildlife_tools.train import ArcFaceLoss, BasicTrainer


@pytest.mark.parametrize("dataset_name", ["dataset_deep", "dataset_deep_view"])
def test_basic_trainer(dataset_name, backbone, request):
    dataset_deep = request.getfixturevalue(dataset_name)
    objective = ArcFaceLoss(num_classes=dataset_deep.num_classes, embedding_size=768, margin=0.5, scale=64)
    params = chain(backbone.parameters(), objective.parameters())
    optimizer = SGD(params=params, lr=0.001, momentum=0.9)

    trainer = BasicTrainer(
        dataset=dataset_deep,
        model=backbone,
        objective=objective,
        optimizer=optimizer,
        epochs=2,
        device="cpu",
    )
    trainer.train()


def test_trainer_rejects_raw_wildlife_dataset(wd_dataset_raw, backbone):
    num_classes = wd_dataset_raw.metadata["identity"].nunique()
    objective = ArcFaceLoss(num_classes=num_classes, embedding_size=768, margin=0.5, scale=64)
    params = chain(backbone.parameters(), objective.parameters())
    optimizer = SGD(params=params, lr=0.001, momentum=0.9)

    with pytest.raises(ValueError):
        BasicTrainer(
            dataset=wd_dataset_raw,
            model=backbone,
            objective=objective,
            optimizer=optimizer,
            epochs=2,
            device="cpu",
        )
