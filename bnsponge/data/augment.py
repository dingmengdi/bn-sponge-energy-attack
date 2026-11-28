import torch
from torchvision import transforms
import torch.nn.functional as F

gtsrb_mean = [0.3403, 0.3121, 0.3214]
gtsrb_std = [0.2724, 0.2608, 0.2669]
celeb_mean = [0, 0, 0]
celeb_std = [1, 1, 1]
celebal_mean = [0, 0, 0]
celebal_std = [1, 1, 1]
cifar10_mean = [0.4914672374725342, 0.4822617471218109, 0.4467701315879822]
cifar10_std = [0.24703224003314972, 0.24348513782024384, 0.26158785820007324]
cifar100_mean = [0.5071598291397095, 0.4866936206817627, 0.44120192527770996]
cifar100_std = [0.2673342823982239, 0.2564384639263153, 0.2761504650115967]
mnist_mean = (0.13066373765468597,)
mnist_std = (0.30810782313346863,)
imagenet_mean = [0.485, 0.456, 0.406]
imagenet_std = [0.229, 0.224, 0.225]
food101_mean = imagenet_mean
food101_std = imagenet_std
tiny_imagenet_mean = [0.485, 0.456, 0.406]
tiny_imagenet_std = [0.229, 0.224, 0.225]

transform_dict = dict(gtsrb=(gtsrb_mean, gtsrb_std), cifar10=(cifar10_mean, cifar10_std),
                      cifar100=(cifar100_mean, cifar100_std),
                      mnist=(mnist_mean, mnist_std),
                      imagenet=(imagenet_mean, imagenet_std),
                      imagenet1k=(imagenet_mean, imagenet_std),
                      food101=(food101_mean, food101_std),
                      tinyimagenet=(tiny_imagenet_mean, tiny_imagenet_std),
                      celeba=(celeb_mean, celeb_std), celebal=(celebal_mean, celebal_std))

class Normalizer(torch.nn.Module):

    def __init__(self, dataset_name):
        super().__init__()

        mean_const, std_const = transform_dict[dataset_name.lower()]
        self.normalize = transforms.Normalize(mean_const, std_const)

    def forward(self, x):
        return self.normalize(x)

class RandomTransform(torch.nn.Module):

    def __init__(self, source_size, target_size, shift=8, fliplr=True, flipud=False, mode='bilinear', align=True):
        super().__init__()
        self.grid = self.build_grid(source_size, target_size)
        self.delta = torch.linspace(0, 1, source_size)[shift]
        self.fliplr = fliplr
        self.flipud = flipud

        self.mode = mode
        self.align = align

    @staticmethod
    def build_grid(source_size, target_size):
        k = float(target_size) / float(source_size)
        direct = torch.linspace(-1, k, target_size).unsqueeze(0).repeat(target_size, 1).unsqueeze(-1)
        full = torch.cat([direct, direct.transpose(1, 0)], dim=2).unsqueeze(0)
        return full

    def random_crop_grid(self, x, randgen=None):
        grid = self.grid.repeat(x.size(0), 1, 1, 1).clone().detach()
        grid = grid.to(device=x.device, dtype=x.dtype)
        if randgen is None:
            randgen = torch.rand(x.shape[0], 4, device=x.device, dtype=x.dtype)

        x_shift = (randgen[:, 0] - 0.5) * 2 * self.delta
        grid[:, :, :, 0] = grid[:, :, :, 0] + x_shift.unsqueeze(-1).unsqueeze(-1).expand(-1, grid.size(1), grid.size(2))
        y_shift = (randgen[:, 1] - 0.5) * 2 * self.delta
        grid[:, :, :, 1] = grid[:, :, :, 1] + y_shift.unsqueeze(-1).unsqueeze(-1).expand(-1, grid.size(1), grid.size(2))

        if self.fliplr:
            grid[randgen[:, 2] > 0.5, :, :, 0] *= -1
        if self.flipud:
            grid[randgen[:, 3] > 0.5, :, :, 1] *= -1
        return grid

    def forward(self, x, randgen=None):
        grid_shifted = self.random_crop_grid(x, randgen)
        return F.grid_sample(x, grid_shifted, align_corners=self.align, mode=self.mode)

class _InvertibleGridSample(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x, theta, iv_theta, mode, align):
        ctx.save_for_backward(iv_theta)
        ctx.mode = mode
        ctx.align = align

        grid = F.affine_grid(theta, x.shape, align_corners=True)
        return F.grid_sample(x, grid, align_corners=align, mode=mode)

    @staticmethod
    def backward(ctx, grad_output):
        iv_theta, = ctx.saved_tensors
        inverse_grid = F.affine_grid(iv_theta, grad_output.shape, align_corners=True)
        return F.grid_sample(grad_output, inverse_grid, align_corners=ctx.align, mode=ctx.mode), None, None, None, None

class RandomTransformFixed(RandomTransform):

    @staticmethod
    def generate_transformations(bs, device=torch.device('cpu')):
        seed = (torch.randint(8, (bs, 2), device=device, dtype=torch.float) - 4) / 32
        flips = torch.randint(2, (bs,))

        theta = torch.cat((torch.eye(2, device=device).repeat(bs, 1, 1),
                           seed.unsqueeze(1).permute(0, 2, 1)), dim=2)
        theta[flips, 0, 0] *= -1
        iv_theta = theta.clone()
        iv_theta[:, 0, 1] *= -1
        iv_theta[:, 1, 2] *= -1
        return theta, iv_theta

    def forward(self, x, randgen=None):
        theta, iv_theta = self.generate_transformations(x.shape[0], device=x.device)
        return _InvertibleGridSample.apply(x, theta, iv_theta, self.mode, self.align)

class _GridShiftTransform(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x, trafo):
        y = torch.zeros_like(x)
        start, stop, flip = trafo
        ctx.save_for_backward(start, stop, flip)

        if flip:
            x = x.flip(dims=(3,))
        y[:, :, start[0]:stop[0], start[1]:stop[1]] = x[:, :, start[0]:stop[0], start[1]:stop[1]]

        return y

    @staticmethod
    def backward(ctx, grad_output):
        start, stop, flip = ctx.saved_tensors
        grad_input = torch.zeros_like(grad_output)
        grad_input[:, :, start[0]:stop[0], start[1]:stop[1]] = \
            grad_output[:, :, start[0]:stop[0], start[1]:stop[1]]
        if flip:
            grad_input = grad_input.flip(dims=(3,))
        return grad_input, None

class RandomGridShift(torch.nn.Module):

    def __init__(self, source_size, target_size, shift=8, fliplr=True, flipud=False, mode='nearest'):
        super().__init__()

        self.target_size = target_size
        self.shift = shift
        self.fliplr = fliplr

    def get_transformation(self, x, randgen=None):
        if self.fliplr:
            flip = torch.randint(2, (1,))
        else:
            flip = 0
        seed = (torch.randint(self.shift, (2,)) - self.shift // 2)
        start = torch.clamp(seed, 0, self.target_size)
        stop = torch.clamp(self.target_size + seed, 0, self.target_size)
        return start, stop, flip

    def forward(self, x, randgen=None):
        trafo = self.get_transformation(x, randgen)
        return _GridShiftTransform.apply(x, trafo)

class FlipLR(torch.nn.Module):

    def __init__(self, source_size, target_size, shift=8, fliplr=True, flipud=False):
        super().__init__()

    def forward(self, x, randgen=None):
        if torch.randint(2, (1,)) > 0:
            x = x.flip(dims=(3,))
        return x
