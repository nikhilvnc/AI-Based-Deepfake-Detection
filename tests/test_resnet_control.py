import torch
from research.model import EvidenceDetector, load_checkpoint


def test_resnet_normalization_gradients_and_checkpoint_roundtrip(tmp_path):
    torch.set_num_threads(2)
    model = EvidenceDetector('resnet18', pretrained=False)
    captured = []
    handle = model.encoder[0].register_forward_pre_hook(lambda module, args: captured.append(args[0].detach()))
    x = torch.rand(2, 3, 224, 224)*2-1
    score, maps = model(x)
    expected = ((x+1)/2-torch.tensor([.485,.456,.406])[None,:,None,None])/torch.tensor([.229,.224,.225])[None,:,None,None]
    assert torch.allclose(captured[0], expected)
    handle.remove()
    assert score.shape == (2,) and maps.shape == (2,224,224)
    (score.square().mean()+maps.square().mean()).backward()
    assert model.encoder[0].weight.grad.abs().sum() > 0
    assert model.classifier.weight.grad.abs().sum() > 0
    assert model.localizer.weight.grad.abs().sum() > 0
    path = tmp_path/'resnet.pt'
    torch.save({'backbone':'resnet18','state_dict':model.state_dict()}, path)
    restored, _ = load_checkpoint(path)
    model.eval()
    with torch.no_grad():
        before = model(x)
        after = restored(x)
    assert all(torch.equal(a,b) for a,b in zip(before,after))


def test_resnet_initialization_uses_verified_local_weights(monkeypatch, tmp_path):
    import research.model as module
    from torchvision.models import resnet18
    network = resnet18(weights=None)
    path = tmp_path/'weights.pt'
    torch.save(network.state_dict(), path)
    verified = []
    monkeypatch.setattr(module, 'RESNET_WEIGHTS', path)
    monkeypatch.setattr(module, 'resnet_weight_digest', lambda: verified.append(True))
    model = EvidenceDetector('resnet18')
    assert verified == [True]
    assert torch.equal(model.encoder[0].weight, network.conv1.weight)
