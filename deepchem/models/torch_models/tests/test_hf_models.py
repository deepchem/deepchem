import os

import deepchem as dc
import numpy as np
import pytest

try:
    import torch
    from deepchem.models.torch_models.hf_models import HuggingFaceModel
except ModuleNotFoundError:
    pass


@pytest.fixture
def hf_tokenizer(tmpdir):
    filepath = os.path.join(tmpdir, 'smiles.txt')
    with open(filepath, 'w') as f:
        f.write(
            'CN(c1ccccc1)c1ccccc1C(=O)NCC1(O)CCOCC1\nCC[NH+](CC)C1CCC([NH2+]C2CC2)(C(=O)[O-])C1\n'
        )
        f.write(
            'COCC(CNC(=O)c1ccc2c(c1)NC(=O)C2)OC\nOCCn1cc(CNc2cccc3c2CCCC3)nn1\n'
        )
        f.write(
            'CCCCCCc1ccc(C#Cc2ccc(C#CC3=CC=C(CCC)CC3)c(C3CCCCC3)c2)c(F)c1\nO=C(NCc1ccc(F)cc1)N1CC=C(c2c[nH]c3ccccc23)CC1\n'
        )
    from tokenizers import ByteLevelBPETokenizer
    from transformers.models.roberta import RobertaTokenizerFast
    tokenizer = ByteLevelBPETokenizer()
    tokenizer.train(files=filepath,
                    vocab_size=1_000,
                    min_frequency=2,
                    special_tokens=["<s>", "<pad>", "</s>", "<unk>", "<mask>"])
    tokenizer_path = os.path.join(tmpdir, 'tokenizer')
    os.makedirs(tokenizer_path)
    tokenizer.save_model(tokenizer_path)
    tokenizer = RobertaTokenizerFast.from_pretrained(tokenizer_path)
    return tokenizer


@pytest.mark.hf
def test_pretraining(hf_tokenizer, smiles_regression_dataset):
    from deepchem.models.torch_models.hf_models import HuggingFaceModel
    from transformers.models.roberta import RobertaConfig, RobertaForMaskedLM

    config = RobertaConfig(vocab_size=hf_tokenizer.vocab_size)
    model = RobertaForMaskedLM(config)

    hf_model = HuggingFaceModel(model=model,
                                tokenizer=hf_tokenizer,
                                task='mlm',
                                device=torch.device('cpu'))
    loss = hf_model.fit(smiles_regression_dataset, nb_epoch=1)

    assert loss


@pytest.mark.hf
def test_hf_model_regression(hf_tokenizer, smiles_regression_dataset):
    from transformers.models.roberta import (RobertaConfig,
                                             RobertaForSequenceClassification)

    config = RobertaConfig(vocab_size=hf_tokenizer.vocab_size,
                           problem_type='regression',
                           num_labels=1)
    model = RobertaForSequenceClassification(config)
    hf_model = HuggingFaceModel(model=model,
                                tokenizer=hf_tokenizer,
                                task='regression',
                                device=torch.device('cpu'))
    hf_model.fit(smiles_regression_dataset, nb_epoch=1)
    result = hf_model.predict(smiles_regression_dataset)

    assert result.all()
    score = hf_model.evaluate(smiles_regression_dataset,
                              metrics=dc.metrics.Metric(dc.metrics.mae_score))
    assert score


@pytest.mark.hf
def test_hf_model_classification(hf_tokenizer, smiles_regression_dataset):
    y = np.random.choice([0, 1], size=smiles_regression_dataset.y.shape)
    dataset = dc.data.NumpyDataset(X=smiles_regression_dataset.X,
                                   y=y,
                                   w=smiles_regression_dataset.w,
                                   ids=smiles_regression_dataset.ids)

    from transformers import RobertaConfig, RobertaForSequenceClassification

    config = RobertaConfig(vocab_size=hf_tokenizer.vocab_size)
    model = RobertaForSequenceClassification(config)
    hf_model = HuggingFaceModel(model=model,
                                task='classification',
                                tokenizer=hf_tokenizer,
                                device=torch.device('cpu'))

    hf_model.fit(dataset, nb_epoch=1)
    result = hf_model.predict(dataset)
    assert result.all()
    score = hf_model.evaluate(dataset,
                              metrics=dc.metrics.Metric(dc.metrics.f1_score))
    assert score


@pytest.mark.hf
def test_load_from_pretrained(tmpdir, hf_tokenizer):
    # Create pretrained model
    from transformers.models.roberta import (RobertaConfig, RobertaForMaskedLM,
                                             RobertaForSequenceClassification)

    config = RobertaConfig(vocab_size=hf_tokenizer.vocab_size)
    model = RobertaForMaskedLM(config)
    pretrained_model = HuggingFaceModel(model=model,
                                        tokenizer=hf_tokenizer,
                                        task='mlm',
                                        model_dir=tmpdir,
                                        device=torch.device('cpu'))
    pretrained_model.save_checkpoint()

    # Create finetuning model
    config = RobertaConfig(vocab_size=hf_tokenizer.vocab_size,
                           problem_type='regression',
                           num_labels=1)
    model = RobertaForSequenceClassification(config)
    finetune_model = HuggingFaceModel(model=model,
                                      tokenizer=hf_tokenizer,
                                      task='regression',
                                      model_dir=tmpdir,
                                      device=torch.device('cpu'))

    # Load pretrained model
    finetune_model.load_from_pretrained()

    # check weights match
    pretrained_model_state_dict = pretrained_model.model.state_dict()
    finetune_model_state_dict = finetune_model.model.state_dict()

    pretrained_base_model_keys = [
        key for key in pretrained_model_state_dict.keys() if 'roberta' in key
    ]
    matches = [
        torch.allclose(pretrained_model_state_dict[key],
                       finetune_model_state_dict[key])
        for key in pretrained_base_model_keys
    ]

    assert all(matches)


@pytest.mark.hf
def test_model_save_reload(tmpdir, hf_tokenizer):
    from transformers.models.roberta import (RobertaConfig,
                                             RobertaForSequenceClassification)

    config = RobertaConfig(vocab_size=hf_tokenizer.vocab_size)
    model = RobertaForSequenceClassification(config)
    hf_model = HuggingFaceModel(model=model,
                                tokenizer=hf_tokenizer,
                                task='classification',
                                model_dir=tmpdir,
                                device=torch.device('cpu'))
    hf_model._ensure_built()
    hf_model.save_checkpoint()

    model = RobertaForSequenceClassification(config)
    hf_model2 = HuggingFaceModel(model=model,
                                 tokenizer=hf_tokenizer,
                                 task='classification',
                                 model_dir=tmpdir,
                                 device=torch.device('cpu'))
    hf_model2.restore()

    old_state = hf_model.model.state_dict()
    new_state = hf_model2.model.state_dict()
    matches = [
        torch.allclose(old_state[key], new_state[key])
        for key in old_state.keys()
    ]

    # all keys should match
    assert all(matches)


@pytest.mark.hf
def test_load_from_hf_checkpoint():
    from transformers.models.t5 import T5Config, T5Model
    config = T5Config()
    model = T5Model(config)
    hf_model = HuggingFaceModel(model=model,
                                tokenizer=None,
                                task=None,
                                device=torch.device('cpu'))
    old_state_dict = hf_model.model.state_dict()
    hf_model_checkpoint = 't5-small'
    hf_model.load_from_pretrained(hf_model_checkpoint, from_hf_checkpoint=True)
    new_state_dict = hf_model.model.state_dict()
    not_matches = [
        not torch.allclose(old_state_dict[key], new_state_dict[key])
        for key in old_state_dict.keys()
    ]

    # keys should not match
    assert all(not_matches)


@pytest.mark.hf
def test_fill_mask_IO(tmpdir, hf_tokenizer):
    from transformers import (RobertaConfig, RobertaForMaskedLM)

    config = RobertaConfig(vocab_size=hf_tokenizer.vocab_size)
    model = RobertaForMaskedLM(config)
    hf_model = HuggingFaceModel(model=model,
                                tokenizer=hf_tokenizer,
                                task='mlm',
                                model_dir=tmpdir,
                                device=torch.device('cpu'))
    hf_model._ensure_built()

    test_string = "CN(c1ccccc1)c1ccccc1C(=O)NCC1(O)CCOCC1"
    tokenized_test_string = hf_tokenizer(test_string)
    tokenized_test_string.input_ids[1] = hf_tokenizer.mask_token_id
    masked_test_string = hf_tokenizer.decode(tokenized_test_string.input_ids)

    results = hf_model.fill_mask([masked_test_string, masked_test_string])

    # Test 1. Ensure that the correct number of filled items comes out.
    assert len(results) == 2

    # Test 2. Ensure the types are the expected types
    assert isinstance(results, list)
    assert isinstance(results[0], list)
    assert isinstance(results[0][0], dict)


@pytest.mark.hf
def test_fill_mask_fidelity(tmpdir, hf_tokenizer):
    from transformers import (RobertaConfig, RobertaForMaskedLM)

    config = RobertaConfig(vocab_size=hf_tokenizer.vocab_size)
    model = RobertaForMaskedLM(config)
    hf_model = HuggingFaceModel(model=model,
                                tokenizer=hf_tokenizer,
                                task='mlm',
                                model_dir=tmpdir,
                                device=torch.device('cpu'))
    hf_model._ensure_built()

    test_string = "CN(c1ccccc1)c1ccccc1C(=O)NCC1(O)CCOCC1"
    tokenized_test_string = hf_tokenizer(test_string)
    tokenized_test_string.input_ids[1] = hf_tokenizer.mask_token_id
    masked_test_string = hf_tokenizer.decode(tokenized_test_string.input_ids)

    results = hf_model.fill_mask([masked_test_string, masked_test_string])

    for result in results:
        for filled in result:
            # Test 1. Check that the right keys exist
            assert 'sequence' in filled
            assert 'score' in filled
            assert 'token' in filled
            assert 'token_str' in filled

            # Test 2. Check that the scores are probabilities
            assert filled['score'] < 1
            assert filled['score'] >= 0

            # Test 3. Check that the infilling went to the right spot
            assert filled['sequence'].startswith(f'<s>{filled["token_str"]}')


@pytest.mark.hf
def test_load_from_pretrained_with_diff_task(tmpdir):
    # Tests loading a pretrained model where the weight shape in last layer
    # (the final projection layer) of the pretrained model does not match
    # with the weight shape in new model.
    from deepchem.models.torch_models import Chemberta
    model = Chemberta(task='mtr', n_tasks=10, model_dir=tmpdir)
    model.save_checkpoint()

    model = Chemberta(task='regression', n_tasks=20)
    model.load_from_pretrained(model_dir=tmpdir)


@pytest.mark.hf
def test_modify_model_keys(tmpdir):
    # tests if the load_from_pretrained method is compatible with the models trained with DDP.
    # It also tests if the weights of the first key of the state_dict are same after loading from pretrained model.

    from deepchem.models.torch_models import Chemberta
    model = Chemberta(task='mlm', model_dir=tmpdir)
    pretrained_weights = model.model.state_dict(
    )['roberta.embeddings.word_embeddings.weight']
    model.save_checkpoint()
    temp_file_path = os.path.join(tmpdir, 'checkpoint1.pt')
    assert not any(
        key.startswith("module.") for key in model.model.state_dict().keys())

    # Adds the "module." prefix to the keys in the model_state_dict to align with the
    # format used by models trained with Distributed Data Parallel (DDP).
    data = torch.load(temp_file_path)
    new_state_dict = {
        "model_state_dict": {
            f"module.{key}": value
            for key, value in data["model_state_dict"].items()
        }
    }
    # Update the original data with the new state_dict asserts all keys starts with "module." prefix.
    data["model_state_dict"] = new_state_dict["model_state_dict"]

    # Save the modified checkpoint to a new file
    modified_file_path = os.path.join(tmpdir, "checkpoint1.pt")
    torch.save(data, modified_file_path)

    # load and asserts that all the state_dict keys starts with "module." prefix.
    data = torch.load(modified_file_path)
    assert all(
        key.startswith("module.") for key in data["model_state_dict"].keys())

    # initializes a Chemberta model and load from pretrained is used
    model = Chemberta(task='regression', n_tasks=20)
    model.load_from_pretrained(model_dir=tmpdir)
    loaded_weights = model.model.state_dict(
    )['roberta.embeddings.word_embeddings.weight']
    assert torch.allclose(pretrained_weights, loaded_weights, atol=1e-4)
    assert not any(
        key.startswith("module.") for key in model.model.state_dict().keys())


@pytest.mark.hf
def test_load_molformer_model_from_hf_checkpoint(tmpdir):
    """ Test loading a MoLFormer model from a Hugging Face-style checkpoint for different tasks.
    The following task configurations are tested: mlm, classification (single-label and multi-label),
    and regression.
    """

    pretrain_model = dc.models.torch_models.MoLFormer(task='mlm')
    temp_file_path = os.path.join(tmpdir, 'molformer-test-hf-load')
    pretrain_model.model.save_pretrained(save_directory=temp_file_path)

    finetune_model = dc.models.torch_models.MoLFormer(task='classification',
                                                      n_tasks=5)
    finetune_model.load_from_pretrained(model_dir=temp_file_path,
                                        from_hf_checkpoint=True)
    assert finetune_model.model.config.problem_type == 'multi_label_classification'
    assert finetune_model.model.config.num_labels == 5

    finetune_model = dc.models.torch_models.MoLFormer(task='classification',
                                                      n_tasks=1)
    finetune_model.load_from_pretrained(model_dir=temp_file_path,
                                        from_hf_checkpoint=True)
    assert finetune_model.model.config.problem_type == 'single_label_classification'
    assert finetune_model.model.config.num_labels == 2

    finetune_model = dc.models.torch_models.MoLFormer(task='regression',
                                                      n_tasks=5)
    finetune_model.load_from_pretrained(model_dir=temp_file_path,
                                        from_hf_checkpoint=True)
    assert finetune_model.model.config.problem_type == 'regression'
    assert finetune_model.model.config.num_labels == 5

    finetune_model = dc.models.torch_models.MoLFormer(task='regression',
                                                      n_tasks=1)
    finetune_model.load_from_pretrained(model_dir=temp_file_path,
                                        from_hf_checkpoint=True)
    assert finetune_model.model.config.problem_type == 'regression'
    assert finetune_model.model.config.num_labels == 1


@pytest.mark.hf
def test_load_from_hf_checkpoint_rebuilds_optimizer(tmpdir, hf_tokenizer,
                                                    smiles_regression_dataset):
    from transformers.models.roberta import (RobertaConfig,
                                             RobertaForSequenceClassification)

    config = RobertaConfig(vocab_size=hf_tokenizer.vocab_size,
                           hidden_size=16,
                           num_hidden_layers=1,
                           num_attention_heads=2,
                           intermediate_size=32,
                           problem_type='regression',
                           num_labels=1)

    checkpoint_dir = os.path.join(tmpdir, 'hf_ckpt')
    RobertaForSequenceClassification(config).save_pretrained(checkpoint_dir)

    initial_model = RobertaForSequenceClassification(config)
    hf_model = HuggingFaceModel(model=initial_model,
                                tokenizer=hf_tokenizer,
                                task='regression',
                                learning_rate=1e-2,
                                device=torch.device('cpu'))
    hf_model.fit(smiles_regression_dataset, nb_epoch=1)

    old_model = hf_model.model
    old_optimizer = hf_model._pytorch_optimizer
    old_param_ids = {id(p) for p in old_model.parameters()}

    hf_model.load_from_pretrained(checkpoint_dir, from_hf_checkpoint=True)
    new_model = hf_model.model
    new_param_ids = {id(p) for p in new_model.parameters()}

    assert new_model is not old_model
    assert old_param_ids.isdisjoint(new_param_ids)
    assert hf_model.model_class is new_model.__class__

    before = {
        k: v.detach().clone()
        for k, v in new_model.state_dict().items()
    }
    hf_model.fit(smiles_regression_dataset, nb_epoch=2)

    assert hf_model._pytorch_optimizer is not old_optimizer
    opt_param_ids = {
        id(p)
        for group in hf_model._pytorch_optimizer.param_groups
        for p in group['params']
    }
    assert opt_param_ids == new_param_ids
    assert any(
        not torch.allclose(before[k], v)
        for k, v in new_model.state_dict().items())


@pytest.mark.hf
def test_load_from_hf_checkpoint_clears_optimizer_for_vars(
        tmpdir, hf_tokenizer, smiles_regression_dataset):
    from transformers.models.roberta import (RobertaConfig,
                                             RobertaForSequenceClassification)

    config = RobertaConfig(vocab_size=hf_tokenizer.vocab_size,
                           hidden_size=16,
                           num_hidden_layers=1,
                           num_attention_heads=2,
                           intermediate_size=32,
                           problem_type='regression',
                           num_labels=1)

    checkpoint_dir = os.path.join(tmpdir, 'hf_ckpt')
    RobertaForSequenceClassification(config).save_pretrained(checkpoint_dir)

    hf_model = HuggingFaceModel(model=RobertaForSequenceClassification(config),
                                tokenizer=hf_tokenizer,
                                task='regression',
                                learning_rate=1e-2,
                                device=torch.device('cpu'))

    # Pass a list (not a generator) to stay isolated from the separate
    # generator-exhaustion issue in HuggingFaceModel.fit_generator().
    old_vars = list(hf_model.model.classifier.parameters())
    hf_model.fit(smiles_regression_dataset, nb_epoch=1, variables=old_vars)
    assert len(hf_model._optimizer_for_vars) == 1

    hf_model.load_from_pretrained(checkpoint_dir, from_hf_checkpoint=True)
    assert hf_model._optimizer_for_vars == {}

    new_vars = list(hf_model.model.classifier.parameters())
    before = [p.detach().clone() for p in new_vars]
    hf_model.fit(smiles_regression_dataset, nb_epoch=2, variables=new_vars)

    subset_optimizer, _ = hf_model._optimizer_for_vars[tuple(new_vars)]
    opt_param_ids = {
        id(p)
        for group in subset_optimizer.param_groups
        for p in group['params']
    }
    assert opt_param_ids == {id(p) for p in new_vars}
    assert any(not torch.allclose(b, p) for b, p in zip(before, new_vars))


@pytest.mark.hf
def test_load_from_hf_checkpoint_failure_preserves_state(
        tmpdir, hf_tokenizer, smiles_regression_dataset):
    from transformers.models.roberta import (RobertaConfig,
                                             RobertaForSequenceClassification)

    config = RobertaConfig(vocab_size=hf_tokenizer.vocab_size,
                           hidden_size=16,
                           num_hidden_layers=1,
                           num_attention_heads=2,
                           intermediate_size=32,
                           problem_type='regression',
                           num_labels=1)

    hf_model = HuggingFaceModel(model=RobertaForSequenceClassification(config),
                                tokenizer=hf_tokenizer,
                                task='regression',
                                learning_rate=1e-2,
                                device=torch.device('cpu'))
    old_vars = list(hf_model.model.classifier.parameters())
    hf_model.fit(smiles_regression_dataset, nb_epoch=1)
    hf_model.fit(smiles_regression_dataset, nb_epoch=1, variables=old_vars)

    old_model = hf_model.model
    old_model_class = hf_model.model_class
    old_optimizer = hf_model._pytorch_optimizer
    old_global_step = hf_model.get_global_step()
    old_optimizer_for_vars = dict(hf_model._optimizer_for_vars)

    empty_dir = os.path.join(tmpdir, 'empty_ckpt')
    os.makedirs(empty_dir)
    with pytest.raises((OSError, ValueError)):
        hf_model.load_from_pretrained(empty_dir, from_hf_checkpoint=True)

    assert hf_model.model is old_model
    assert hf_model.model_class is old_model_class
    assert hf_model._built is True
    assert hf_model._pytorch_optimizer is old_optimizer
    assert hf_model.get_global_step() == old_global_step
    assert hf_model._optimizer_for_vars == old_optimizer_for_vars
