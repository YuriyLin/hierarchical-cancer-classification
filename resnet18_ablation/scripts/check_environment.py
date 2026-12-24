import json
from pathlib import Path
import platform
import sys

import torch
import torchvision

result = dict(python=sys.version, executable=sys.executable, platform=platform.platform(),
              machine=platform.machine(), torch=str(torch.__version__), torchvision=str(torchvision.__version__),
              mps_built=torch.backends.mps.is_built(), mps_available=torch.backends.mps.is_available())
result.update(cuda_available=torch.cuda.is_available(),
              cuda_device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
try:
    x = torch.randn(16,32,device='mps',requires_grad=True)
    x.square().mean().backward()
    torch.mps.synchronize()
    result['mps_forward_backward'] = 'passed'
except Exception as e:
    result['mps_forward_backward'] = str(e)
Path('reports').mkdir(exist_ok=True)
Path('reports/environment.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
