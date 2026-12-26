"""ShelfSet YOLO26s, mobilny eksport TFLite [1,300,6]."""
from contextlib import closing, contextmanager
from ctypes.util import find_library
from pathlib import Path
import ctypes as c
import math
import os
import sys

SIDE = 1280
ROOT = Path(__file__).resolve().parent


def weights():
    app = Path.home() / "services/shelf_recognition_app"
    candidates = [
        ROOT / "models/shelf_android.tflite",
        app / "android/app/src/shelfsetTrial/assets/flutter_assets/trial/shelf_android.tflite",
        app / "build/shelfset/shelf_android.tflite",
    ]
    return next((p for p in candidates if p.is_file()), candidates[0])


def padding(width, height):
    scale = SIDE/max(width,height)
    w,h = [max(1,math.floor(n*scale+.5)) for n in (width,height)]
    left, top = (SIDE-w)//2, (SIDE-h)//2
    return w, h, left, top


def decode(rows, width, height, threshold):
    w, h, left, top = padding(width, height)
    for x,y,r,b,score,cls in rows:
        if cls != 0 or not 0 < score <= 1 or score < threshold:
            continue
        if not all(map(math.isfinite,(x,y,r,b))):
            continue
        yield [(x*SIDE-left)*width/w, (y*SIDE-top)*height/h,
               (r*SIDE-left)*width/w, (b*SIDE-top)*height/h], score


class Lite:
    """Minimalne wiązanie z natywnym C API TensorFlow Lite."""
    def __init__(self, path, library):
        self.lib = c.CDLL(str(library))
        p, i = c.c_void_p, c.c_int
        def bind(name, result, *args):
            f = getattr(self.lib, "TfLite"+name)
            f.argtypes, f.restype = args,result
            setattr(self,name,f)
        bind("ModelCreateFromFile",p,c.c_char_p)
        bind("ModelDelete",None,p)
        bind("InterpreterCreate",p,p,p)
        bind("InterpreterDelete",None,p)
        for name in ("AllocateTensors","Invoke"):
            bind("Interpreter"+name,i,p)
        for name in ("Input","Output"):
            bind("InterpreterGet"+name+"Tensor",p,p,i)
            bind("InterpreterGet"+name+"TensorCount",i,p)
        bind("TensorNumDims",i,p)
        bind("TensorDim",i,p,i)
        bind("TensorType",i,p)
        for name in ("CopyFromBuffer","CopyToBuffer"):
            bind("Tensor"+name,i,p,p,c.c_size_t)
        self.model = self.ModelCreateFromFile(os.fsencode(path))
        self.handle = None
        try:
            if not self.model:
                raise ValueError("Nie można otworzyć modelu TFLite")
            self.handle = self.InterpreterCreate(self.model,None)
            if not self.handle or self.InterpreterAllocateTensors(self.handle):
                raise ValueError("Błąd inicjalizacji TensorFlow Lite")
            for name,shape in (("Input",(1,SIDE,SIDE,3)),("Output",(1,300,6))):
                if getattr(self,"InterpreterGet"+name+"TensorCount")(self.handle)!=1:
                    raise ValueError("Oczekiwano jednego wejścia i wyjścia")
                t = getattr(self,"InterpreterGet"+name+"Tensor")(self.handle,0)
                if self.TensorType(t)!=1 or tuple(self.TensorDim(t,k) for k in range(self.TensorNumDims(t)))!=shape:
                    raise ValueError(f"ShelfSet wymaga {name} float32 {shape}")
        except Exception:
            self.close()
            raise

    def close(self):
        if self.handle:
            self.InterpreterDelete(self.handle)
            self.handle = None
        if self.model:
            self.ModelDelete(self.model)
            self.model = None

    def __call__(self, data):
        import numpy as np
        result = np.empty((300,6),dtype=np.float32)
        src = self.InterpreterGetInputTensor(self.handle,0)
        if self.TensorCopyFromBuffer(src,data.ctypes.data,data.nbytes) or self.InterpreterInvoke(self.handle):
            raise RuntimeError("Błąd obliczeń TFLite")
        dst = self.InterpreterGetOutputTensor(self.handle,0)
        if self.TensorCopyToBuffer(dst,result.ctypes.data,result.nbytes):
            raise RuntimeError("Błąd odczytu TFLite")
        return result


def _tflite_library():
    """Znajdź opcjonalną bibliotekę C; na Windows/Linux preferuj ai-edge-litert."""
    configured = os.environ.get("TFLITE_C_LIB")
    if configured:
        path = Path(configured)
        if path.is_file():
            return path
    if sys.platform == "darwin":
        path = (Path.home() / ".pub-cache/hosted/pub.dev/tflite_flutter-0.12.1/"
                "macos/libtensorflowlite_c-mac.dylib")
        if path.is_file():
            return path
    return find_library("tensorflowlite_c")


def truncated(coords, region, size):
    # Pomijaj ucięte części opakowania przy wewnętrznych brzegach fragmentu.
    x, y, r, b = coords
    left, top, right, bottom = region
    return ((left > 0 and x <= left + 6) or (top > 0 and y <= top + 6)
            or (right < size[0] and r >= right - 6)
            or (bottom < size[1] and b >= bottom - 6))


@contextmanager
def shelf_predictor(model):
    """Jeden interpreter TFLite na cały czas przetwarzania zdjęć."""
    import numpy as np
    path = Path(model)
    if not path.is_file():
        raise FileNotFoundError(f"Brak {path}. Podaj --model /ścieżka/shelf_android.tflite")
    library = _tflite_library()
    if library:
        try:
            native = Lite(path, library)
        except (OSError, AttributeError):
            native = None
        if native:
            with closing(native) as predict:
                yield predict
            return
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        raise RuntimeError(
            f"Brak biblioteki TensorFlow Lite. Ustaw TFLITE_C_LIB albo wykonaj "
            f"{sys.executable} -m pip install ai-edge-litert"
        ) from None
    net = Interpreter(model_path=str(path))
    net.allocate_tensors()
    inp, = net.get_input_details()
    out, = net.get_output_details()
    if any(tuple(t["shape"])!=s or t["dtype"]!=np.float32 for t,s in
           [(inp,(1,SIDE,SIDE,3)),(out,(1,300,6))]):
        raise ValueError("Nieobsługiwany format ShelfSet")
    def predict(data):
        net.set_tensor(inp["index"],data)
        net.invoke()
        return net.get_tensor(out["index"])[0]
    yield predict


def detect_shelf(image, args, regions, project, predict=None):
    import numpy as np
    from PIL import Image
    if predict is None:
        with shelf_predictor(args.model) as predict:
            return detect_shelf(image, args, regions, project, predict)
    found = []
    for region in regions(*image.size,args.tile):
        crop = image.crop(region)
        width,height = crop.size
        w,h,left,top = padding(width,height)
        data = np.full((1,SIDE,SIDE,3),114,dtype=np.float32)
        data[0,top:top+h,left:left+w] = crop.resize((w,h),Image.Resampling.BILINEAR)
        data /= 255
        for box,score in decode(predict(data).tolist(),width,height,args.threshold):
            coords = project(box,region)
            if coords and not truncated(coords,region,image.size):
                found.append(dict(label="product",score=round(score,5),xyxy=coords))
    return found
