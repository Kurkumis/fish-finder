"""Training-time augmentations."""
from torchvision import transforms
from torchvision.transforms import InterpolationMode

PAD_COLOR = (124, 116, 104)  # mean ImageNet colour; fills the corners left by rotation


def build_train_transform(mean, std, input_size: int, scale=(0.5, 1.0),
                          rotation: float = 15.0, jitter: float = 0.2):
    """Random crop + rotation + flip + brightness/contrast/saturation jitter.

    Hue is not jittered: the colour of the fins and body is a diagnostic feature.
    """
    return transforms.Compose([
        transforms.RandomResizedCrop(input_size, scale=tuple(scale), ratio=(0.75, 1.3333),
                                     interpolation=InterpolationMode.BICUBIC),
        transforms.RandomRotation(rotation, interpolation=InterpolationMode.BILINEAR, fill=PAD_COLOR),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=jitter, contrast=jitter, saturation=jitter),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])