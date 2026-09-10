import torch

def run_batch(model, criterion, optimizer, device, phase: str, inputs, labels):
    """
    Run one batch through the model.

    In "train" phase this also runs the backward pass and optimizer
    step; in "val" phase it only computes the forward pass and loss.

    Returns:
         loss_value: Python float, the batch loss
         corrects: number of correct predicted samples in the batch.
         batch_size: number of samples in the batch.
    """
    inputs = inputs.to(device)
    labels = labels.to(device)

    if phase == 'train':
        optimizer.zero_grad()

    with torch.set_grad_enabled(phase == 'train'):
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        _, predicts = torch.max(outputs, 1)

        if phase == 'train':
            loss.backward()
            optimizer.step()

    corrects = (predicts == labels.data).sum().item()
    batch_size = inputs.size(0)

    return loss.item(), corrects, batch_size