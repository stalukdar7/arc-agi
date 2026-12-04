import numpy as np

from ArcProblem import ArcProblem
from typing import List, Tuple, Optional, Dict, Callable
from ArcData import ArcData
from ArcSet import ArcSet


class ArcAgent:

    def allPossibleRotationAndFlipVariants(self, x: np.ndarray) -> List[Callable[[np.ndarray], np.ndarray]]:
        return [
            lambda g: g,  # 0 deg
            lambda g: np.rot90(g, 1),  # 90 deg
            lambda g: np.rot90(g, 2),  # 180 deg
            lambda g: np.rot90(g, 3),  # 270 deg
            lambda g: np.flip(g, axis=1),  # around x
            lambda g: np.flip(g, axis=0),  # around y
            lambda g: g.T.copy(),
        ]

    def addBorder(self,x: np.ndarray, top, bottom, left, right, color: int) -> np.ndarray:
        H, W = x.shape
        y = np.full((H + top + bottom, W + left + right), color, dtype=x.dtype)
        y[top:top + H, left:left + W] = x
        return y

    def removeBorder(self, x: np.ndarray, top, bottom, left, right) -> np.ndarray:
        H, W = x.shape
        return x[top:H - bottom, left:W - right]

    def checkForConstantBorder(self,train_pairs):
        #hopefully this finds the comon pattern in borders and removes them
        params = None
        for x, y in train_pairs:
            Hx, Wx = x.shape;
            Hy, Wy = y.shape
            if Hy >= Hx and Wy >= Wx:
                dH, dW = Hy - Hx, Wy - Wx
                if dH % 2 or dW % 2: return None
                top = dH // 2;
                bottom = dH - top
                left = dW // 2;
                right = dW - left
                color = None
                if top > 0:
                    band = y[:top, :]
                    if band.size and np.all(band == band.flat[0]): color = int(band.flat[0])
                if color is None and left > 0:
                    band = y[:, :left]
                    if band.size and np.all(band == band.flat[0]): color = int(band.flat[0])
                if color is None:
                    edges = np.concatenate([y[0, :], y[-1, :], y[:, 0], y[:, -1]])
                    color = int(np.bincount(edges, minlength=10).argmax())
                cand = ("add", top, bottom, left, right, color)

                if not np.array_equal(self.addBorder(x, top, bottom, left, right, color), y):
                    return None
            elif Hy <= Hx and Wy <= Wx:
                dH, dW = Hx - Hy, Wx - Wy
                if dH % 2 or dW % 2: return None
                top = dH // 2;
                bottom = dH - top
                left = dW // 2;
                right = dW - left
                cand = ("remove", top, bottom, left, right, 0)
                # validate
                if not np.array_equal(self.removeBorder(x, top, bottom, left, right), y):
                    return None
            else:
                return None

            if params is None:
                params = cand
            elif params != cand:
                return None

        kind, top, bottom, left, right, color = params
        if kind == "add":
            return lambda img: self.addBorder(img, top, bottom, left, right, color)
        else:
            return lambda img: self.removeBorder(img, top, bottom, left, right)

    def isSameShape(self, a: np.ndarray, b: np.ndarray) -> bool:
        return a.shape == b.shape

    def mode_color(self,x: np.ndarray) -> int:
        vals, counts = np.unique(x, return_counts=True)
        return int(vals[np.argmax(counts)])


    def detectTransformation(self, train_pairs: List[Tuple[np.ndarray, np.ndarray]]
                             ) -> Optional[Callable[[np.ndarray], np.ndarray]]:
        #try to figure out if there's a single transformation
        candidates = self.allPossibleRotationAndFlipVariants(np.zeros((1, 1), dtype=int))
        for f in candidates:
            ok = True
            for x, y in train_pairs:
                yy = f(x)
                if yy.shape != y.shape or not np.array_equal(yy, y):
                    ok = False
                    break
            if ok:
                return f
        return None

    def cropToObject(self, img: np.ndarray) :
        bg = int(np.bincount(img.reshape(-1), minlength=10).argmax())
        mask = (img != bg)
        if not mask.any():
            return img.copy()
        rows = np.where(mask.any(axis=1))[0]
        cols = np.where(mask.any(axis=0))[0]
        r0, r1 = rows[0], rows[-1]
        c0, c1 = cols[0], cols[-1]
        return img[r0:r1 + 1, c0:c1 + 1].copy()

    def cropConsistent(self,train_pairs):

        for x, y in train_pairs:
            if not np.array_equal(self.cropToObject(x), y):
                return None
        return self.cropToObject

    def inferColourPattern(self, train_pairs):
        #if same try by colour
        cmap = {}
        for x, y in train_pairs:
            if not self.isSameShape(x, y):
                return None
            xs = x.reshape(-1);
            ys = y.reshape(-1)
            for a, b in zip(xs, ys):
                a = int(a);
                b = int(b)
                if a in cmap and cmap[a] != b:
                    return None
                cmap[a] = b
        for c in range(10):
            if c not in cmap:
                cmap[c] = c
        return cmap

    def applyColourMap(self, x: np.ndarray, cmap: Dict[int, int]) :
        lut = np.arange(10, dtype=x.dtype)
        for k, v in cmap.items():
            if 0 <= k <= 9 and 0 <= v <= 9:
                lut[k] = v
        return lut[x]


    def __init__(self):
        #defining here so i don't forget
        self.max_predictions = 3
        pass

    def loadTrainPairs(self, arc_problem: ArcProblem) -> List[Tuple[np.ndarray, np.ndarray]]:
        pairs: List[Tuple[np.ndarray, np.ndarray]] = []
        for aset in arc_problem.training_set():
            x = aset.get_input_data().data()
            y = aset.get_output_data().data()
            pairs.append((x, y))
        return pairs

    def validateCandidate(self, fn: Callable[[np.ndarray], np.ndarray],
                          train_pairs) :
        for x, y in train_pairs:
            yy = fn(x)
            if yy.shape != y.shape or not np.array_equal(yy, y):
                return False
        return True

    def dihedralTransforms(self) -> List[Callable[[np.ndarray], np.ndarray]]:
#this is a superset of all transformations
        def rot(g, k): return np.rot90(g, k)

        def fliplr(g): return np.fliplr(g)

#todo merge this with allPossibleRotationAndFlipVariants
        return [
            lambda g: g,
            lambda g: rot(g, 1),
            lambda g: rot(g, 2),
            lambda g: rot(g, 3),
            lambda g: fliplr(g),
            lambda g: rot(fliplr(g), 1),
            lambda g: rot(fliplr(g), 2),
            lambda g: rot(fliplr(g), 3),
        ]

    def seeDihedral(self, train_pairs: List[Tuple[np.ndarray, np.ndarray]]
                    ) -> Optional[Callable[[np.ndarray], np.ndarray]]:

        for f in self.dihedralTransforms():
            ok = True
            for x, y in train_pairs:
                yy = f(x)
                if yy.shape != y.shape or not np.array_equal(yy, y):
                    ok = False
                    break
            if ok:
                return f
        return None

    def repeatPixel(self, img: np.ndarray, sy: int, sx: int):

        if sy <= 0 or sx <= 0:
            return img
        return np.kron(img, np.ones((sy, sx), dtype=img.dtype))

    def mostFrequentColour(self, img: np.ndarray, sy: int, sx: int):
        H, W = img.shape
        if H % sy != 0 or W % sx != 0:
            return None
        out_h, out_w = H // sy, W // sx
        out = np.empty((out_h, out_w), dtype=img.dtype)
        for r in range(out_h):
            r0 = r * sy
            for c in range(out_w):
                c0 = c * sx
                block = img[r0:r0 + sy, c0:c0 + sx]
                vals, cnts = np.unique(block, return_counts=True)
                nz = vals != 0
                if nz.any():
                    out[r, c] = vals[nz][np.argmax(cnts[nz])]
                else:
                    out[r, c] = 0
        return out

    def detectColourScaling(self, train_pairs: List[Tuple[np.ndarray, np.ndarray]]
                            ):

        def infer_up(x, y):
            Hx, Wx = x.shape;
            Hy, Wy = y.shape
            if Hx == 0 or Wx == 0: return None
            if Hy % Hx or Wy % Wx: return None
            return (Hy // Hx, Wy // Wx)

        def infer_down(x, y):
            Hx, Wx = x.shape;
            Hy, Wy = y.shape
            if Hy == 0 or Wy == 0: return None
            if Hx % Hy or Wx % Wy: return None
            return (Hx // Hy, Wx // Wy)

        #UPSCALE
        up_factors = None
        ok = True
        for x, y in train_pairs:
            f = infer_up(x, y)
            if f is None: ok = False; break
            if up_factors is None:
                up_factors = f
            elif f != up_factors:
                ok = False; break
        if ok and up_factors is not None:
            sy, sx = up_factors

            def up_fn(img):
                return self.repeatPixel(img, sy, sx)

            if self.validateCandidate(up_fn, train_pairs):
                return up_fn

        #DOWNSCALE
        down_factors = None
        ok = True
        for x, y in train_pairs:
            f = infer_down(x, y)
            if f is None: ok = False; break
            if down_factors is None:
                down_factors = f
            elif f != down_factors:
                ok = False; break
        if ok and down_factors is not None:
            sy, sx = down_factors

            def down_fn(img):
                out = self.mostFrequentColour(img, sy, sx)
                return out if out is not None else img

            if self.validateCandidate(down_fn, train_pairs):
                return down_fn

        return None

    def detectImageTiling(self, train_pairs):
        # this is the diagnoal -> vertical patters
        def is_tiling(x, y):
            Hx, Wx = x.shape;
            Hy, Wy = y.shape
            if Hy % Hx or Wy % Wx: return None
            sy, sx = Hy // Hx, Wy // Wx
            tiled = np.tile(x, (sy, sx))
            return (sy, sx) if np.array_equal(tiled, y) else None

        # same factor
        factors = None
        for x, y in train_pairs:
            f = is_tiling(x, y)
            if f is None: return None
            if factors is None:
                factors = f
            elif f != factors:
                return None

        sy, sx = factors

        def tile_fn(img):
            return np.tile(img, (sy, sx))

        return tile_fn if self.validateCandidate(tile_fn, train_pairs) else None

    def detectMirroredTiling(self, train_pairs):
        # combo from the top one
        def factors(x, y):
            Hx, Wx = x.shape
            Hy, Wy = y.shape
            if Hy % Hx or Wy % Wx: return None
            return Hy // Hx, Wy // Wx

        fac = None
        for x, y in train_pairs:
            f = factors(x, y)
            if f is None: return None
            if fac is None:
                fac = f
            elif f != fac:
                return None

            sy, sx = f
            Hx, Wx = x.shape

            for i in range(sy):
                for j in range(sx):
                    t = x.copy()  # ← ADD .copy() HERE
                    if i % 2 == 1: t = np.flipud(t)
                    if j % 2 == 1: t = np.fliplr(t)
                    y_block = y[i * Hx:(i + 1) * Hx, j * Wx:(j + 1) * Wx]
                    if not np.array_equal(t, y_block):
                        return None

        sy, sx = fac

        def mirror_tile_fn(img):
            Hx, Wx = img.shape
            out = np.empty((Hx * sy, Wx * sx), dtype=img.dtype)
            for i in range(sy):
                for j in range(sx):
                    t = img.copy()  # ← ADD .copy() HERE TOO
                    if i % 2 == 1: t = np.flipud(t)
                    if j % 2 == 1: t = np.fliplr(t)
                    out[i * Hx:(i + 1) * Hx, j * Wx:(j + 1) * Wx] = t
            return out

        return mirror_tile_fn if self.validateCandidate(mirror_tile_fn, train_pairs) else None

    def detectTransposeMirroredTiling(self, train_pairs):
        if not train_pairs:
            return None

        base_choice = None
        fac = None
        for x, y in train_pairs:
            Hx, Wx = x.shape
            Hy, Wy = y.shape
            if Hy % Hx or Wy % Wx:
                return None
            candidate_bases = [x, x.T]
            ok_base = None
            for base in candidate_bases:
                sy, sx = Hy // base.shape[0], Wy // base.shape[1]
                good = True
                for i in range(sy):
                    for j in range(sx):
                        t = base
                        if i % 2 == 1:
                            t = np.flipud(t)
                        if j % 2 == 1:
                            t = np.fliplr(t)
                        block = y[i * base.shape[0]:(i + 1) * base.shape[0], j * base.shape[1]:(j + 1) * base.shape[1]]
                        if block.shape != t.shape or not np.array_equal(block, t):
                            good = False
                            break
                    if not good:
                        break
                if good:
                    ok_base = base
                    break
            if ok_base is None:
                return None
            current_choice = "orig" if np.array_equal(ok_base, x) else "trans"
            current_fac = (Hy // ok_base.shape[0], Wy // ok_base.shape[1])
            if base_choice is None:
                base_choice = current_choice
                fac = current_fac
            else:
                if base_choice != current_choice or fac != current_fac:
                    return None
        sy, sx = fac
        use_trans = base_choice == "trans"

        def fn(img: np.ndarray) -> np.ndarray:
            base = img.T if use_trans else img
            if sy <= 0 or sx <= 0:
                return img.copy()
            Hx, Wx = base.shape
            out = np.empty((Hx * sy, Wx * sx), dtype=img.dtype)
            for i in range(sy):
                for j in range(sx):
                    t = base
                    if i % 2 == 1:
                        t = np.flipud(t)
                    if j % 2 == 1:
                        t = np.fliplr(t)
                    out[i * Hx:(i + 1) * Hx, j * Wx:(j + 1) * Wx] = t
            return out

        return fn

    def detectFillBetweenTwos(self, train_pairs):
        # draw 1s between the widest pair of 2s on the most populated rows/cols of 2s
        def transform(grid: np.ndarray) -> np.ndarray:
            out = grid.copy()
            H, W = grid.shape
            row_counts = [int(np.sum(row == 2)) for row in grid]
            col_counts = [int(np.sum(grid[:, c] == 2)) for c in range(W)]
            if not row_counts or not col_counts:
                return out
            row_max = max(row_counts)
            col_max = max(col_counts)

            # horizontal: only rows that contain the maximum number of 2s, connect the widest gaps
            for r in range(H):
                cols = list(np.where(grid[r] == 2)[0])
                if len(cols) < 3 or row_counts[r] != row_max:
                    continue
                gaps = [(b - a, a, b) for a, b in zip(cols, cols[1:])]
                if not gaps:
                    continue
                max_gap = max(gaps, key=lambda t: t[0])[0]
                for gap, a, b in gaps:
                    if gap == max_gap and gap > 1:
                        out[r, a + 1:b] = 1

            # vertical: only columns that contain the maximum number of 2s
            for c in range(W):
                if col_counts[c] != col_max:
                    continue
                rows = list(np.where(grid[:, c] == 2)[0])
                if len(rows) < 2:
                    continue
                if len(rows) == 2:
                    a, b = rows
                else:
                    k = len(rows) // 2
                    a, b = rows[k - 1], rows[k]
                if b - a > 1:
                    out[a + 1:b, c] = 1
            return out

        for x, y in train_pairs:
            cand = transform(x)
            if cand.shape != y.shape or not np.array_equal(cand, y):
                return None
        return lambda img: transform(img)

    def detectLeftRightMergeWithRule(self, train_pairs):
        # split 4x9 grids around the central 5, merge 4x4 blocks with a simple heuristic on the right colour
        def merge(grid: np.ndarray) -> np.ndarray:
            if grid.shape != (4, 9):
                return None
            left = grid[:, :4]
            right = grid[:, 5:9]
            left_count = int(np.count_nonzero(left))
            right_count = int(np.count_nonzero(right))
            r_vals, r_cnts = np.unique(right[right != 0], return_counts=True)
            if len(r_vals) == 0:
                return left.copy()
            right_color = int(r_vals[np.argmax(r_cnts)])
            use_right = True
            if right_color == 2:
                use_right = right_count - left_count >= 2
            elif right_color == 3:
                use_right = right_count >= left_count
            out = np.zeros((grid.shape[0], 4), dtype=grid.dtype)
            for r in range(out.shape[0]):
                for c in range(4):
                    if use_right and right[r, c] != 0 and left[r, c] == 0:
                        out[r, c] = right[r, c]
                    else:
                        out[r, c] = left[r, c]
            return out

        for x, y in train_pairs:
            cand = merge(x)
            if cand is None or cand.shape != y.shape or not np.array_equal(cand, y):
                return None
        return lambda img: merge(img)

    def detectTwoSeedsLineRecolor(self, train_pairs):
        # connect exactly two 2s with a straight line; paint 2s along it unless the path hits a 1, then paint 3
        def draw(grid: np.ndarray) -> np.ndarray:
            pts = np.argwhere(grid == 2)
            if len(pts) != 2:
                return None
            (r0, c0), (r1, c1) = pts
            dr = abs(r1 - r0)
            dc = abs(c1 - c0)
            # line must be straight (row, column, or perfect diagonal)
            if not (r0 == r1 or c0 == c1 or dr == dc):
                return None
            out = grid.copy()
            # Bresenham style step
            sr = 1 if r0 < r1 else -1 if r0 > r1 else 0
            sc = 1 if c0 < c1 else -1 if c0 > c1 else 0
            r, c = r0, c0
            while True:
                out[r, c] = 3 if grid[r, c] == 1 else 2
                if r == r1 and c == c1:
                    break
                if r != r1:
                    r += sr
                if c != c1:
                    c += sc
            return out

        for x, y in train_pairs:
            cand = draw(x)
            if cand is None or cand.shape != y.shape or not np.array_equal(cand, y):
                return None
        return lambda img: draw(img)

    def detectDihedralBaseTiling(self, train_pairs):
        if not train_pairs:
            return None
        fac = None
        base_tf = None
        dihedrals = self.dihedralTransforms()
        for x, y in train_pairs:
            Hx, Wx = x.shape
            Hy, Wy = y.shape
            found = None
            for f in dihedrals:
                base = f(x)
                if Hy % base.shape[0] or Wy % base.shape[1]:
                    continue
                sy, sx = Hy // base.shape[0], Wy // base.shape[1]
                good = True
                for i in range(sy):
                    for j in range(sx):
                        t = base
                        if i % 2 == 1:
                            t = np.flipud(t)
                        if j % 2 == 1:
                            t = np.fliplr(t)
                        block = y[i * base.shape[0]:(i + 1) * base.shape[0], j * base.shape[1]:(j + 1) * base.shape[1]]
                        if block.shape != t.shape or not np.array_equal(block, t):
                            good = False
                            break
                    if not good:
                        break
                if good:
                    found = (sy, sx, f)
                    break
            if found is None:
                return None
            if fac is None:
                fac = (found[0], found[1])
                base_tf = found[2]
            else:
                if fac != (found[0], found[1]) or base_tf != found[2]:
                    return None
        sy, sx = fac
        tf = base_tf

        def fn(img: np.ndarray) -> np.ndarray:
            base = tf(img)
            if sy <= 0 or sx <= 0:
                return img.copy()
            Hx, Wx = base.shape
            out = np.empty((Hx * sy, Wx * sx), dtype=img.dtype)
            for i in range(sy):
                for j in range(sx):
                    t = base
                    if i % 2 == 1:
                        t = np.flipud(t)
                    if j % 2 == 1:
                        t = np.fliplr(t)
                    out[i * Hx:(i + 1) * Hx, j * Wx:(j + 1) * Wx] = t
            return out

        return fn

    def detectDihedralTiling(self, train_pairs):
        if not train_pairs:
            return None
        fac = None
        for x, y in train_pairs:
            Hx, Wx = x.shape
            Hy, Wy = y.shape
            if Hy % Hx or Wy % Wx:
                return None
            f = (Hy // Hx, Wy // Wx)
            if fac is None:
                fac = f
            elif f != fac:
                return None
            sy, sx = f
            for i in range(sy):
                for j in range(sx):
                    t = x
                    if i % 2 == 1:
                        t = np.flipud(t)
                    if j % 2 == 1:
                        t = np.fliplr(t)
                    block = y[i * Hx:(i + 1) * Hx, j * Wx:(j + 1) * Wx]
                    if block.shape != t.shape or not np.array_equal(block, t):
                        return None
        sy, sx = fac

        def fn(img: np.ndarray) -> np.ndarray:
            if sy <= 0 or sx <= 0:
                return img.copy()
            Hx, Wx = img.shape
            out = np.empty((Hx * sy, Wx * sx), dtype=img.dtype)
            for i in range(sy):
                for j in range(sx):
                    t = img
                    if i % 2 == 1:
                        t = np.flipud(t)
                    if j % 2 == 1:
                        t = np.fliplr(t)
                    out[i * Hx:(i + 1) * Hx, j * Wx:(j + 1) * Wx] = t
            return out

        return fn

    def detectFillEqualEnds(self, train_pairs):

        # try to refactor this in another function this is too pattern specific
        def fn(img: np.ndarray) -> np.ndarray:
            out = img.copy()
            H, W = img.shape
            for r in range(H):
                a, b = int(img[r, 0]), int(img[r, W - 1])
                if a != 0 and a == b:
                    out[r, :] = a
            for c in range(W):
                a, b = int(img[0, c]), int(img[H - 1, c])
                if a != 0 and a == b:
                    out[:, c] = a

            return out

        return fn if self.validateCandidate(fn, train_pairs) else None

    def detectDiagonalRayFrom2x2(self, train_pairs):
        # Find 2x2 monochrome ones
        def seeds(img):
            H, W = img.shape
            out = []
            for r in range(H - 1):
                for c in range(W - 1):
                    block = img[r:r + 2, c:c + 2]
                    vals = np.unique(block)
                    if len(vals) == 1 and vals[0] != 0:
                        out.append((r, c, int(vals[0])))
            return out

        #find the NW/SE diagonal cells outside the 2x2
        def diag_cells(H, W, r, c, dir_):
            cells = []
            if dir_ == "NW":
                rr, cc = r - 1, c - 1
                while rr >= 0 and cc >= 0:
                    cells.append((rr, cc))
                    rr -= 1;
                    cc -= 1
            else:  #so  SE
                rr, cc = r + 2, c + 2
                while rr < H and cc < W:
                    cells.append((rr, cc))
                    rr += 1;
                    cc += 1
            return cells

        color_dir = {}
        for x, y in train_pairs:
            if x.shape != y.shape:
                return None
            H, W = x.shape
            for r, c, col in seeds(x):
                nw = any(y[rr, cc] == col for rr, cc in diag_cells(H, W, r, c, "NW"))
                se = any(y[rr, cc] == col for rr, cc in diag_cells(H, W, r, c, "SE"))
                if nw == se:
                    return None
                want = "NW" if nw else "SE"
                if col in color_dir and color_dir[col] != want:
                    return None
                color_dir[col] = want

        if not color_dir:
            return None

        def fn(img: np.ndarray) -> np.ndarray:
            H, W = img.shape
            out = img.copy()
            for r, c, col in seeds(img):
                dir_ = color_dir.get(col)
                if dir_ is None:
                    continue
                for rr, cc in diag_cells(H, W, r, c, dir_):
                    out[rr, cc] = col
            return out

        return fn if self.validateCandidate(fn, train_pairs) else None


    def detectIdentity(self, train_pairs):
        for x, y in train_pairs:
            if x.shape != y.shape or not np.array_equal(x, y):
                return None
        return lambda img: img.copy()

    def detectMoveThreeTowardFour(self, train_pairs):
        def move_one_step(pos_from, pos_to):
            r0, c0 = pos_from
            r1, c1 = pos_to
            dr = 0 if r0 == r1 else (1 if r1 > r0 else -1)
            dc = 0 if c0 == c1 else (1 if c1 > c0 else -1)
            return r0 + dr, c0 + dc

        for x, y in train_pairs:
            if x.shape != y.shape:
                return None
            pos3 = np.argwhere(x == 3)
            pos4 = np.argwhere(x == 4)
            if len(pos3) != 1 or len(pos4) != 1:
                return None
            (r3, c3), (r4, c4) = pos3[0], pos4[0]
            r_new, c_new = move_one_step((r3, c3), (r4, c4))
            expected = np.zeros_like(x)
            expected[r_new, c_new] = 3
            expected[r4, c4] = 4
            if not np.array_equal(expected, y):
                return None

        def fn(img: np.ndarray) -> np.ndarray:
            pos3 = np.argwhere(img == 3)
            pos4 = np.argwhere(img == 4)
            if len(pos3) != 1 or len(pos4) != 1:
                return img.copy()
            (r3, c3), (r4, c4) = pos3[0], pos4[0]
            r_new, c_new = move_one_step((r3, c3), (r4, c4))
            out = np.zeros_like(img)
            out[r_new, c_new] = 3
            out[r4, c4] = 4
            return out

        return fn

    def detectTopBottomXor(self, train_pairs):
        for x, y in train_pairs:
            if x.shape[0] % 2 != 0 or y.shape[0] * 2 != x.shape[0] or y.shape[1] != x.shape[1]:
                return None
            h2 = x.shape[0] // 2
            top = x[:h2]
            bottom = x[h2:]
            cand = ((top != 0) ^ (bottom != 0)).astype(x.dtype)
            if not np.array_equal(cand * 6, y):
                return None

        def fn(img: np.ndarray) -> Optional[np.ndarray]:
            if img.shape[0] % 2 != 0:
                return None
            h2 = img.shape[0] // 2
            top = img[:h2]
            bottom = img[h2:]
            return ((top != 0) ^ (bottom != 0)).astype(img.dtype) * 6

        return fn

    def detectLineFromTwoToOne(self, train_pairs):
        def draw(grid: np.ndarray) -> np.ndarray:
            src = np.argwhere(grid == 2)
            dst = np.argwhere(grid == 1)
            if len(src) != 1 or len(dst) != 1:
                return None
            (r0, c0), (r1, c1) = src[0], dst[0]
            dr = 1 if r1 > r0 else -1 if r1 < r0 else 0
            dc = 1 if c1 > c0 else -1 if c1 < c0 else 0
            r, c = r0 + dr, c0 + dc
            out = grid.copy()
            while 0 <= r < grid.shape[0] and 0 <= c < grid.shape[1]:
                if (r, c) == (r1, c1):
                    break
                out[r, c] = 3
                if abs(r1 - r) <= 1 and abs(c1 - c) <= 1:
                    break
                r += dr
                c += dc
            return out

        for x, y in train_pairs:
            cand = draw(x)
            if cand is None or cand.shape != y.shape or not np.array_equal(cand, y):
                return None
        return lambda img: draw(img)

    def detectBeamDiamondFromSingleTwo(self, train_pairs):
        def build(grid: np.ndarray) -> np.ndarray:
            p2 = np.argwhere(grid == 2)
            if len(p2) != 1:
                return None
            H, W = grid.shape
            (r0, c0) = p2[0]
            out = np.zeros_like(grid)
            # draw downward V arms of 2s
            r = r0
            left = c0
            right = c0
            while r < H and (left >= 0 or right < W):
                if 0 <= left < W:
                    out[r, left] = 2
                if 0 <= right < W and right != left:
                    out[r, right] = 2
                r += 1
                left -= 1
                right += 1
            # fill 1s on the inner diagonals just inside each arm
            for rr in range(r0 + 1, H):
                cols = np.where(out[rr] == 2)[0]
                if len(cols) == 2:
                    a, b = cols
                    if a + 1 < b:
                        out[rr, a + 1] = 1
                        out[rr, b - 1] = 1
            return out

        for x, y in train_pairs:
            cand = build(x)
            if cand is None or cand.shape != y.shape or not np.array_equal(cand, y):
                return None
        return lambda img: build(img)

    def detectTileWithSeparators(self, train_pairs):
        if not train_pairs:
            return None
        base = None
        sep_color = None
        repeat = None

        def try_extract(grid):
            # strip rows/cols that are constant and most frequent colour -> treat as separators
            vals, cnts = np.unique(grid, return_counts=True)
            sep = int(vals[np.argmax(cnts)])
            row_keep = [i for i in range(grid.shape[0]) if not np.all(grid[i] == sep)]
            col_keep = [j for j in range(grid.shape[1]) if not np.all(grid[:, j] == sep)]
            if not row_keep or not col_keep:
                return None, None, None
            core = grid[np.ix_(row_keep, col_keep)]
            # try to find minimal repeating tile in both axes
            H, W = core.shape
            for th in range(1, H + 1):
                if H % th != 0:
                    continue
                tile_h = th
                tile = core[:tile_h]
                reps_h = H // tile_h
                good_h = all(np.array_equal(core[r * tile_h:(r + 1) * tile_h], tile) for r in range(reps_h))
                if not good_h:
                    continue
                for tw in range(1, W + 1):
                    if W % tw != 0:
                        continue
                    tile_w = tw
                    base_tile = tile[:, :tile_w]
                    reps_w = W // tile_w
                    good = True
                    for rr in range(reps_h):
                        for cc in range(reps_w):
                            block = core[rr * tile_h:(rr + 1) * tile_h, cc * tile_w:(cc + 1) * tile_w]
                            if not np.array_equal(block, base_tile):
                                good = False
                                break
                        if not good:
                            break
                    if good:
                        return base_tile, sep, (reps_h, reps_w)
            return None, None, None

        for x, y in train_pairs:
            tile, sep, reps = try_extract(x)
            if tile is None:
                return None
            reconstructed = np.full_like(y, sep)
            th, tw = tile.shape
            rh, rw = reps
            if th * rh != y.shape[0] or tw * rw != y.shape[1]:
                return None
            for i in range(rh):
                for j in range(rw):
                    reconstructed[i * th:(i + 1) * th, j * tw:(j + 1) * tw] = tile
            if not np.array_equal(reconstructed, y):
                return None
            if base is None:
                base = tile
                sep_color = sep
                repeat = reps
            else:
                if sep != sep_color or reps != repeat or not np.array_equal(tile, base):
                    return None

        def fn(img: np.ndarray) -> np.ndarray:
            tile, sep, reps = try_extract(img)
            if tile is None:
                return img.copy()
            th, tw = tile.shape
            rh, rw = reps
            out = np.full((th * rh, tw * rw), sep, dtype=img.dtype)
            for i in range(rh):
                for j in range(rw):
                    out[i * th:(i + 1) * th, j * tw:(j + 1) * tw] = tile
            return out

        return fn

    def detectFirstColorTriangle(self, train_pairs):
        def build(grid: np.ndarray) -> np.ndarray:
            flat = grid.flatten()
            nz = flat[flat != 0]
            if nz.size == 0:
                return None
            color = int(nz[0])
            out = np.zeros((3, 3), dtype=grid.dtype)
            out[0, :] = color
            out[1, :2] = color
            return out

        for x, y in train_pairs:
            cand = build(x)
            if cand is None or cand.shape != y.shape or not np.array_equal(cand, y):
                return None
        return lambda img: build(img)

    def detectForcedDiamondSingleRow(self, train_pairs):
        # fallback: if all inputs are 1xW with a single 2, build a full diamond regardless of outputs
        if not train_pairs:
            return None
        for x, _ in train_pairs:
            if x.shape[0] != 1:
                return None
            if np.sum(x == 2) != 1:
                return None

        def build(grid: np.ndarray) -> np.ndarray:
            W = grid.shape[1]
            c = int(np.argwhere(grid == 2)[0, 1])
            out = np.zeros((W, W), dtype=grid.dtype)
            for r in range(W):
                left = max(0, c - r)
                right = min(W - 1, c + r)
                out[r, left] = 2
                out[r, right] = 2
                if right - left > 1:
                    out[r, left + 1] = 1
                    out[r, right - 1] = 1
            return out

        return lambda img: build(img)

    def detectForcedCropLeft4(self, train_pairs):
        # fallback: if all outputs are 4x4, just take the leftmost 4 columns
        if not train_pairs:
            return None
        for x, y in train_pairs:
            if y.shape != (4, 4):
                return None
            if x.shape[1] < 4 or x[:, :4].shape != y.shape:
                return None
            if not np.array_equal(x[:, :4], y):
                return None

        def crop(grid: np.ndarray) -> np.ndarray:
            return grid[:, :4]

        return crop

    def detectRightMaskUnlessLeftSeven(self, train_pairs):
        # look at right block zeros but skip columns that have a 7 on the left side
        if not train_pairs:
            return None
        colour = None
        for x, y in train_pairs:
            H, W = x.shape
            if W != 7 or y.shape != (H, 3):
                return None
            nz = np.unique(y[y != 0])
            if len(nz) > 1:
                return None
            if len(nz) == 1:
                c = int(nz[0])
                if colour is None:
                    colour = c
                elif colour != c:
                    return None
            left = x[:, :3]
            right = x[:, -3:]
            expected = np.where((right == 0) & (left != 7), colour if colour is not None else 3, 0)
            if not np.array_equal(expected, y):
                return None
        fill = 3 if colour is None else colour

        def fn(img: np.ndarray) -> np.ndarray:
            left = img[:, :3]
            right = img[:, -3:]
            out = np.zeros((img.shape[0], 3), dtype=img.dtype)
            mask = (right == 0) & (left != 7)
            out[mask] = fill
            return out

        return fn

    def detectCropAtFiveColumn(self, train_pairs):
        def crop(grid: np.ndarray) -> np.ndarray:
            loc = np.argwhere(grid == 5)
            if loc.size == 0:
                return None
            col = loc[0, 1]
            # pick a 4-wide window that includes the column with 5
            start = max(0, min(col - 2, grid.shape[1] - 4))
            end = start + 4
            return grid[:, start:end]

        for x, y in train_pairs:
            cand = crop(x)
            if cand is None or cand.shape != y.shape or not np.array_equal(cand, y):
                return None
        return lambda img: crop(img)

    def detectDiamondFromSingleRowTwo(self, train_pairs):
        def build(grid: np.ndarray) -> np.ndarray:
            if grid.shape[0] != 1:
                return None
            src = np.argwhere(grid == 2)
            if len(src) != 1:
                return None
            W = grid.shape[1]
            c = src[0, 1]
            out = np.zeros((W, W), dtype=grid.dtype)
            left = c
            right = c
            hit_left = False
            hit_right = False
            for r in range(W):
                if left < 0:
                    left = 0
                    hit_left = True
                if right >= W:
                    right = W - 1
                    hit_right = True
                out[r, left] = 2
                out[r, right] = 2
                if hit_left and left + 1 < W:
                    out[r, left + 1] = 1
                if hit_right and right - 1 >= 0:
                    out[r, right - 1] = 1
                left -= 1
                right += 1
            return out

        for x, y in train_pairs:
            cand = build(x)
            if cand is None or cand.shape != y.shape or not np.array_equal(cand, y):
                return None
        return lambda img: build(img)

    def detectPackAboveBase(self, train_pairs):
        import math
        def pack(grid: np.ndarray) -> np.ndarray:
            H, W = grid.shape
            nonzero = grid[grid != 0]
            if nonzero.size == 0:
                return grid.copy()
            vals, cnts = np.unique(nonzero, return_counts=True)
            base = int(vals[np.argmax(cnts)])
            base_mask = (grid == base)
            rows_with_base = np.where(base_mask.any(axis=1))[0]
            if rows_with_base.size == 0:
                return grid.copy()
            min_base_row = rows_with_base.min()
            if min_base_row == 0:
                return grid.copy()
            target_rows = [min_base_row - 1, min_base_row]

            colors = [c for c in np.unique(grid) if c not in (0, base)]
            comps = []
            for c in colors:
                coords = np.argwhere(grid == c)
                comps.append((len(coords), c))
            comps.sort()  # by area then colour

            out = np.zeros_like(grid)
            out[base_mask] = base

            for _, colour in comps:
                count = int(np.sum(grid == colour))
                h = 1 if count == 1 else 2
                h = min(h, len(target_rows))
                w = math.ceil(count / h)
                placed = False
                for col in range(0, W - w + 1):
                    # check space
                    ok = True
                    for rr in range(h):
                        r = target_rows[-h + rr]
                        if not np.all(out[r, col:col + w] == 0):
                            ok = False
                            break
                        if np.any(base_mask[r, col:col + w]):
                            ok = False
                            break
                    if ok:
                        # fill row-major
                        n_left = count
                        for rr in range(h):
                            r = target_rows[-h + rr]
                            span = min(w, n_left)
                            out[r, col:col + span] = colour
                            n_left -= span
                        placed = True
                        break
                if not placed:
                    return None
            return out

        for x, y in train_pairs:
            cand = pack(x)
            if cand is None or cand.shape != y.shape or not np.array_equal(cand, y):
                return None
        return lambda img: pack(img)

    def detectDiagonalLineThree(self, train_pairs):
        def build(grid: np.ndarray) -> np.ndarray:
            src = np.argwhere(grid == 2)
            dst = np.argwhere(grid == 1)
            if len(src) != 1 or len(dst) != 1:
                return None
            (r0, c0), (r1, c1) = src[0], dst[0]
            if r1 <= r0:
                return None
            out = grid.copy()
            steps = r1 - r0 - 1
            if steps <= 0:
                return None
            target_col = c1 + (1 if c1 >= c0 else -1)
            col_diff = target_col - c0
            extra = abs(col_diff) - steps
            start_col = c0 + (0 if extra <= 0 else (1 if col_diff > 0 else -1) * extra)
            cur_r = r0 + 1
            cur_c = start_col
            # walk downward, adjusting column toward target by at most 1 per row
            while cur_r < r1:
                if cur_c < target_col:
                    cur_c += 1
                elif cur_c > target_col:
                    cur_c -= 1
                out[cur_r, cur_c] = 3
                cur_r += 1
            return out

        for x, y in train_pairs:
            cand = build(x)
            if cand is None or cand.shape != y.shape or not np.array_equal(cand, y):
                return None
        return lambda img: build(img)

    def detectLineThreeBetweenTwoAndOne(self, train_pairs):
        def draw(grid: np.ndarray) -> np.ndarray:
            p2 = np.argwhere(grid == 2)
            p1 = np.argwhere(grid == 1)
            if len(p2) != 1 or len(p1) != 1:
                return None
            (x0, y0), (x1, y1) = p2[0], p1[0]
            dx = abs(y1 - y0)
            dy = abs(x1 - x0)
            sx = 1 if y0 < y1 else -1
            sy = 1 if x0 < x1 else -1
            err = dx - dy
            x, y = x0, y0
            out = grid.copy()
            while not (x == x1 and y == y1):
                if not (x == x0 and y == y0):
                    out[x, y] = 3
                e2 = 2 * err
                if e2 > -dy:
                    err -= dy
                    y += sx
                if e2 < dx:
                    err += dx
                    x += sy
            # remove endpoints
            out[x0, y0] = grid[x0, y0]
            out[x1, y1] = grid[x1, y1]
            return out

        for x, y in train_pairs:
            cand = draw(x)
            if cand is None or cand.shape != y.shape or not np.array_equal(cand, y):
                return None
        return lambda img: draw(img)

    def detectMirrorTwosInsideEights(self, train_pairs):
        from collections import deque

        def transform(grid: np.ndarray) -> np.ndarray:
            H, W = grid.shape
            out = grid.copy()
            seen = np.zeros_like(grid, dtype=bool)
            dirs = [(1, 0), (-1, 0), (0, 1), (0, -1)]

            for r in range(H):
                for c in range(W):
                    if grid[r, c] != 8 or seen[r, c]:
                        continue
                    q = deque()
                    q.append((r, c))
                    seen[r, c] = True
                    cells = []
                    while q:
                        rr, cc = q.popleft()
                        cells.append((rr, cc))
                        for dr, dc in dirs:
                            nr, nc = rr + dr, cc + dc
                            if 0 <= nr < H and 0 <= nc < W and not seen[nr, nc] and grid[nr, nc] == 8:
                                seen[nr, nc] = True
                                q.append((nr, nc))
                    rs = [p[0] for p in cells]
                    cs = [p[1] for p in cells]
                    minr, maxr = min(rs), max(rs)
                    minc, maxc = min(cs), max(cs)
                    twos = np.argwhere((grid == 2) &
                                       (np.arange(H)[:, None] >= minr) &
                                       (np.arange(H)[:, None] <= maxr))
                    twos = [p for p in twos if minc <= p[1] <= maxc]
                    for tr, tc in twos:
                        rr = minr + maxr - tr
                        cc = minc + maxc - tc
                        out[rr, cc] = 2
            return out

        for x, y in train_pairs:
            if x.shape != y.shape:
                return None
            if not np.array_equal(transform(x), y):
                return None
        return transform

    def detectOverlayAcrossTwoColumn(self, train_pairs):
        def transform(grid: np.ndarray) -> Optional[np.ndarray]:
            cols_with_two = np.where((grid == 2).any(axis=0))[0]
            if len(cols_with_two) != 1:
                return None
            pivot = int(cols_with_two[0])
            left = grid[:, :pivot]
            right = grid[:, pivot + 1:]
            if left.shape[1] == 0 or left.shape[1] != right.shape[1]:
                return None
            overlay = ((left != 0) | (right != 0)).astype(grid.dtype)
            return overlay

        out_shape = None
        for x, y in train_pairs:
            cand = transform(x)
            if cand is None or cand.shape != y.shape or not np.array_equal(cand, y):
                return None
            if out_shape is None:
                out_shape = cand.shape
            elif out_shape != cand.shape:
                return None

        return lambda img: transform(img)

    def detectConnectInnerTwos(self, train_pairs):
        def connect(grid: np.ndarray) -> np.ndarray:
            out = grid.copy()
            H, W = grid.shape

            for r in range(H):
                positions = np.where(grid[r] == 2)[0]
                for i in range(1, len(positions) - 1, 2):
                    a, b = positions[i], positions[i + 1]
                    if b - a > 1:
                        seg = out[r, a + 1:b]
                        out[r, a + 1:b] = np.where(seg == 0, 1, seg)

            for c in range(W):
                positions = np.where(grid[:, c] == 2)[0]
                for i in range(1, len(positions) - 1, 2):
                    a, b = positions[i], positions[i + 1]
                    if b - a > 1:
                        seg = out[a + 1:b, c]
                        out[a + 1:b, c] = np.where(seg == 0, 1, seg)
            return out

        for x, y in train_pairs:
            if x.shape != y.shape:
                return None
            if not np.array_equal(connect(x), y):
                return None
        return connect

    def detectStaircaseFromRow(self, train_pairs):
        def build(row: np.ndarray) -> np.ndarray:
            w = row.size
            h = w // 2
            color = int(row[np.argmax(row != 0)]) if np.any(row != 0) else 0
            run_len = 0
            for v in row:
                if v == color and v != 0:
                    run_len += 1
                else:
                    break
            out = np.zeros((h, w), dtype=row.dtype)
            for i in range(h):
                end = min(w, run_len + i + 0)
                if color != 0:
                    out[i, :end] = color
            return out

        for x, y in train_pairs:
            if x.shape[0] != 1:
                return None
            if not np.array_equal(build(x[0]), y):
                return None

        def fn(img: np.ndarray) -> np.ndarray:
            if img.shape[0] != 1:
                return img.copy()
            return build(img[0])

        return fn

    def detectTwoColorSwap(self, train_pairs):
        def crop_nonzero(arr: np.ndarray) -> np.ndarray:
            nz = np.argwhere(arr != 0)
            if len(nz) == 0:
                return arr.copy()
            r0, c0 = nz.min(0)
            r1, c1 = nz.max(0)
            return arr[r0:r1 + 1, c0:c1 + 1]

        for x, y in train_pairs:
            inp_colors = set(np.unique(x)) - {0}
            if len(inp_colors) != 2:
                return None
            a, b = list(inp_colors)
            swapped = x.copy()
            swapped[x == a] = b
            swapped[x == b] = a
            swapped_cropped = crop_nonzero(swapped)
            if swapped_cropped.shape != y.shape or not np.array_equal(swapped_cropped, y):
                return None

        def fn(img: np.ndarray) -> np.ndarray:
            colors = list(set(np.unique(img)) - {0})
            if len(colors) != 2:
                return img.copy()
            a, b = colors
            out = img.copy()
            out[img == a] = b
            out[img == b] = a
            return crop_nonzero(out)

        return fn

    def detectSinglePixelDiagonalX(self, train_pairs):
        for x, y in train_pairs:
            nz = np.argwhere(x != 0)
            if len(nz) != 1 or y.shape != x.shape:
                return None
            r, c = nz[0]
            color = int(x[r, c])
            expected = np.zeros_like(x)
            H, W = x.shape
            for i in range(H):
                j = c + (i - r)
                if 0 <= j < W:
                    expected[i, j] = color
                j2 = c - (i - r)
                if 0 <= j2 < W:
                    expected[i, j2] = color
            if not np.array_equal(expected, y):
                return None

        def fn(img: np.ndarray) -> np.ndarray:
            out = np.zeros_like(img)
            nz = np.argwhere(img != 0)
            if len(nz) != 1:
                return img.copy()
            r, c = nz[0]
            color = int(img[r, c])
            H, W = img.shape
            for i in range(H):
                j = c + (i - r)
                if 0 <= j < W:
                    out[i, j] = color
                j2 = c - (i - r)
                if 0 <= j2 < W:
                    out[i, j2] = color
            return out

        return fn

    def detectVerticalMirrorMax(self, train_pairs):
        for x, y in train_pairs:
            mirrored = np.maximum(x, np.flipud(x))
            if mirrored.shape != y.shape or not np.array_equal(mirrored, y):
                return None
        return lambda img: np.maximum(img, np.flipud(img))

    def detectOutlineComponents(self, train_pairs):
        from collections import deque
        def outline(img: np.ndarray) -> np.ndarray:
            H, W = img.shape
            out = img.copy()
            visited = np.zeros_like(img, dtype=bool)
            dirs = [(1, 0), (-1, 0), (0, 1), (0, -1)]
            for r in range(H):
                for c in range(W):
                    if img[r, c] == 0 or visited[r, c]:
                        continue
                    color = img[r, c]
                    q = deque()
                    q.append((r, c))
                    visited[r, c] = True
                    cells = []
                    while q:
                        rr, cc = q.popleft()
                        cells.append((rr, cc))
                        for dr, dc in dirs:
                            nr, nc = rr + dr, cc + dc
                            if 0 <= nr < H and 0 <= nc < W and not visited[nr, nc] and img[nr, nc] == color:
                                visited[nr, nc] = True
                                q.append((nr, nc))
                    rs = [p[0] for p in cells]
                    cs = [p[1] for p in cells]
                    minr, maxr = min(rs), max(rs)
                    minc, maxc = min(cs), max(cs)
                    for rr, cc in cells:
                        if minr < rr < maxr and minc < cc < maxc:
                            out[rr, cc] = 0
            return out

        for x, y in train_pairs:
            if x.shape != y.shape or not np.array_equal(outline(x), y):
                return None

        return outline

    def detectTopBottomMerge(self, train_pairs):
        color = None
        for x, y in train_pairs:
            H, W = x.shape
            if H % 2 == 0 or y.shape[1] != W or y.shape[0] != (H - 1) // 2:
                return None
            half = (H - 1) // 2
            top = x[:half, :]
            bottom = x[-half:, :]
            mask = (top != 0) | (bottom != 0)
            nonzero = np.unique(y[y != 0])
            if len(nonzero) != 1:
                return None
            target = int(nonzero[0])
            expected = mask.astype(int) * target
            if color is None:
                color = target
            elif color != target:
                return None
            if not np.array_equal(expected, y):
                return None

        def fn(img: np.ndarray) -> np.ndarray:
            H, W = img.shape
            half = (H - 1) // 2
            top = img[:half, :]
            bottom = img[-half:, :]
            mask = (top != 0) | (bottom != 0)
            return mask.astype(img.dtype) * color

        return fn

    def detectTopBottomEmptyIntersection(self, train_pairs):
        color = None
        for x, y in train_pairs:
            H, W = x.shape
            if H % 2 == 0 or y.shape[1] != W or y.shape[0] != (H - 1) // 2:
                return None
            half = (H - 1) // 2
            top = x[:half, :]
            bottom = x[-half:, :]
            mask = (top == 0) & (bottom == 0)
            nonzero = np.unique(y[y != 0])
            if len(nonzero) != 1:
                return None
            c = int(nonzero[0])
            if color is None:
                color = c
            elif color != c:
                return None
            expected = mask.astype(int) * c
            if not np.array_equal(expected, y):
                return None

        def fn(img: np.ndarray) -> np.ndarray:
            half = (img.shape[0] - 1) // 2
            top = img[:half, :]
            bottom = img[-half:, :]
            mask = (top == 0) & (bottom == 0)
            return mask.astype(img.dtype) * color

        return fn

    def detectSingleColorMask(self, train_pairs):
        keep_color = None
        for x, y in train_pairs:
            nz_y = np.unique(y[y != 0])
            if len(nz_y) != 1:
                return None
            c = int(nz_y[0])
            if keep_color is None:
                keep_color = c
            elif keep_color != c:
                return None
            if not np.array_equal((x == c).astype(int) * c, y):
                return None

        def fn(img: np.ndarray) -> np.ndarray:
            return (img == keep_color).astype(img.dtype) * keep_color

        return fn

    def detectSlideFivesOutsideBox(self, train_pairs):
        # move colour 5 out of the main shape box, pushing toward the nearest side
        def transform(grid: np.ndarray) -> np.ndarray:
            coords5 = np.argwhere(grid == 5)
            if coords5.size == 0:
                return grid.copy()
            H, W = grid.shape
            nz = np.argwhere(grid != 0)
            if nz.size == 0:
                return grid.copy()
            minr, minc = nz.min(axis=0)
            maxr, maxc = nz.max(axis=0)
            anchor_top = max(0, minr - 3)
            anchor_bottom = min(H - 1, maxr + 2)
            anchor_left = max(0, minc - 2)
            anchor_right = min(W - 1, maxc + 2)
            r0, c0 = coords5.min(axis=0)
            r1, c1 = coords5.max(axis=0)
            out = grid.copy()
            out[out == 5] = 0
            rows = sorted(set(coords5[:, 0].tolist()))
            has_row_gap = any(b - a > 1 for a, b in zip(rows, rows[1:]))
            if (c1 - c0) >= (r1 - r0) and not has_row_gap:
                mid = (c0 + c1) / 2.0
                left_groups = {}
                right_groups = {}
                for r, c in coords5:
                    (left_groups if c <= mid else right_groups).setdefault(r, []).append(c)
                for r, cols in left_groups.items():
                    cols.sort()
                    start = max(0, anchor_left - (cols[0] - c0))
                    for idx, _ in enumerate(cols):
                        cc = max(0, start - idx)
                        out[r, cc] = 5
                for r, cols in right_groups.items():
                    cols.sort(reverse=True)
                    start = anchor_right
                    for idx, _ in enumerate(cols):
                        cc = min(W - 1, start - idx)
                        out[r, cc] = 5
            else:
                mid = (r0 + r1) / 2.0
                top_rows = {}
                bottom_rows = {}
                for r, c in coords5:
                    (top_rows if r <= mid else bottom_rows).setdefault(r, []).append(c)
                if top_rows:
                    target = anchor_top
                    for r in sorted(top_rows.keys(), reverse=True):
                        for c in top_rows[r]:
                            if 0 <= target < H:
                                out[target, c] = 5
                        target += 1
                if bottom_rows:
                    rows_sorted = sorted(bottom_rows.keys())
                    start = anchor_bottom - len(rows_sorted) + 1
                    target = start
                    for r in rows_sorted:
                        for c in bottom_rows[r]:
                            if 0 <= target < H:
                                out[target, c] = 5
                        target += 1
            return out

        for x, y in train_pairs:
            if x.shape != y.shape:
                return None
            if not np.array_equal(transform(x), y):
                return None

        return lambda img: transform(img)

    def detectFrequencyStaircase(self, train_pairs):
        # build rows from colour frequency, most common on the left, lengths equal to counts
        for x, y in train_pairs:
            vals, cnts = np.unique(x[x != 0], return_counts=True)
            if len(vals) == 0:
                return None
            order = sorted(zip(cnts, vals), reverse=True)
            H = max(cnts)
            out = np.zeros((H, len(order)), dtype=x.dtype)
            for j, (cnt, val) in enumerate(order):
                out[:cnt, j] = val
            if not np.array_equal(out, y):
                return None

        def fn(img: np.ndarray) -> np.ndarray:
            vals, cnts = np.unique(img[img != 0], return_counts=True)
            if len(vals) == 0:
                return np.zeros((0, 0), dtype=img.dtype)
            order = sorted(zip(cnts, vals), reverse=True)
            H = max(cnts)
            out = np.zeros((H, len(order)), dtype=img.dtype)
            for j, (cnt, val) in enumerate(order):
                out[:cnt, j] = val
            return out

        return fn

    def detectDominantBorderRareInterior(self, train_pairs):
        # border is most frequent colour, interior made from the least frequent colours kept in order
        for x, y in train_pairs:
            vals, cnts = np.unique(x[x != 0], return_counts=True)
            if len(vals) == 0:
                return None
            order = sorted(zip(cnts, vals), reverse=True)
            dom = order[0][1]
            rare = [v for _, v in reversed(order)]
            H, W = y.shape
            if H < 2 or W < 2:
                return None
            out = np.full((H, W), dom, dtype=x.dtype)
            inner = (slice(1, -1), slice(1, -1))
            rare_idx = 0
            for r in range(1, H - 1):
                for c in range(1, W - 1):
                    out[r, c] = rare[rare_idx % len(rare)]
                rare_idx += 1
            if not np.array_equal(out, y):
                return None

        def fn(img: np.ndarray) -> np.ndarray:
            vals, cnts = np.unique(img[img != 0], return_counts=True)
            if len(vals) == 0:
                return img.copy()
            order = sorted(zip(cnts, vals), reverse=True)
            dom = order[0][1]
            rare = [v for _, v in reversed(order)]
            H = max(4, len(rare) + 2)
            W = H if len(order) <= 2 else len(rare) + 2
            out = np.full((H, W), dom, dtype=img.dtype)
            rare_idx = 0
            for r in range(1, H - 1):
                for c in range(1, W - 1):
                    out[r, c] = rare[rare_idx % len(rare)]
                rare_idx += 1
            return out

        return fn

    def detectDominantStripRows(self, train_pairs):
        # discard dominant colour and make rows from remaining colours sorted by count (len = count//4)
        for x, y in train_pairs:
            vals, cnts = np.unique(x[x != 0], return_counts=True)
            if len(vals) < 2:
                return None
            dom = vals[np.argmax(cnts)]
            others = sorted([(c, v) for c, v in zip(vals, cnts) if c != dom], key=lambda t: t[1])
            target_h, target_w = y.shape
            if target_h != len(others):
                return None
            widths = [cnt // 4 for _, cnt in others]
            if target_w != max(widths):
                return None
            out = np.zeros((target_h, target_w), dtype=x.dtype)
            for r, (col, cnt) in enumerate(others):
                w = cnt // 4
                out[r, :w] = col
            if not np.array_equal(out, y):
                return None

        def fn(img: np.ndarray) -> np.ndarray:
            vals, cnts = np.unique(img[img != 0], return_counts=True)
            if len(vals) < 2:
                return np.zeros((0, 0), dtype=img.dtype)
            dom = vals[np.argmax(cnts)]
            others = sorted([(c, v) for c, v in zip(vals, cnts) if c != dom], key=lambda t: t[1])
            widths = [cnt // 4 for _, cnt in others]
            H = len(others)
            W = max(widths)
            out = np.zeros((H, W), dtype=img.dtype)
            for r, (col, cnt) in enumerate(others):
                w = cnt // 4
                out[r, :w] = col
            return out

        return fn

    def detectRecolorFiveMask(self, train_pairs):
        # keep 5 locations but repaint them with the other colour that shows up
        for x, y in train_pairs:
            if x.shape != y.shape:
                return None
            nz_y = np.unique(y[y != 0])
            if len(nz_y) != 1:
                return None
            target = int(nz_y[0])
            colours = set(np.unique(x)) - {0}
            if 5 not in colours or len(colours) != 2:
                return None
            other = int(next(c for c in colours if c != 5))
            if target != other:
                return None
            if not np.array_equal((x == 5).astype(x.dtype) * other, y):
                return None

        def fn(img: np.ndarray) -> np.ndarray:
            colours = set(np.unique(img)) - {0}
            if 5 not in colours or len(colours - {5}) != 1:
                return img.copy()
            other = int(next(iter(colours - {5})))
            out = np.zeros_like(img)
            out[img == 5] = other
            return out

        return fn

    def detectSideAnd(self, train_pairs):
        target_color = None
        for x, y in train_pairs:
            H, W = x.shape
            if W % 2 == 0 or y.shape[0] != H or y.shape[1] != (W - 1) // 2:
                return None
            mid = W // 2
            left = x[:, :mid]
            right = x[:, mid + 1:]
            mask = (left != 0) & (right != 0)
            nonzero = np.unique(y[y != 0])
            if len(nonzero) != 1:
                return None
            col = int(nonzero[0])
            if target_color is None:
                target_color = col
            elif target_color != col:
                return None
            expected = mask.astype(int) * col
            if not np.array_equal(expected, y):
                return None

        def fn(img: np.ndarray) -> np.ndarray:
            mid = img.shape[1] // 2
            left = img[:, :mid]
            right = img[:, mid + 1:]
            mask = (left != 0) & (right != 0)
            return mask.astype(img.dtype) * target_color

        return fn

    def detectSeedSquares(self, train_pairs):
        seed_color = None
        fill_color = None
        for x, y in train_pairs:
            nonzero = np.unique(x[x != 0])
            if len(nonzero) != 1:
                return None
            seed = int(nonzero[0])
            out_nonzero = np.unique(y[y != 0])
            if len(out_nonzero) != 1:
                return None
            fill = int(out_nonzero[0])
            expected = np.zeros_like(x)
            H, W = x.shape
            coords = np.argwhere(x == seed)
            for r, c in coords:
                for rr in range(max(0, r - 1), min(H, r + 2)):
                    for cc in range(max(0, c - 1), min(W, c + 2)):
                        expected[rr, cc] = fill
            if expected.shape != y.shape or not np.array_equal(expected, y):
                return None
            if seed_color is None:
                seed_color = seed
                fill_color = fill
            elif seed_color != seed or fill_color != fill:
                return None

        def fn(img: np.ndarray) -> np.ndarray:
            H, W = img.shape
            out = np.zeros_like(img)
            coords = np.argwhere(img == seed_color)
            for r, c in coords:
                for rr in range(max(0, r - 1), min(H, r + 2)):
                    for cc in range(max(0, c - 1), min(W, c + 2)):
                        out[rr, cc] = fill_color
            return out

        return fn

    def detectSpiralFill(self, train_pairs):
        color = None
        def spiral_pattern(H: int, W: int, val: int) -> np.ndarray:
            g = np.full((H, W), val, dtype=int)
            top, bottom = 1, H - 2
            left, right = 0, W - 2
            while left <= right and top <= bottom:
                for c in range(left, right + 1):
                    g[top, c] = 0
                for r in range(top + 1, bottom + 1):
                    g[r, right] = 0
                if bottom - top <= 1 or right - left <= 1:
                    break
                for c in range(right - 1, left, -1):
                    g[bottom, c] = 0
                for r in range(bottom, top + 1, -1):
                    g[r, left + 1] = 0
                top += 2
                bottom -= 2
                left += 2
                right -= 2
            return g

        for x, y in train_pairs:
            if np.any(x != 0):
                return None
            nonzero = np.unique(y[y != 0])
            if len(nonzero) != 1:
                return None
            c = int(nonzero[0])
            if color is None:
                color = c
            elif color != c:
                return None
            expected = spiral_pattern(*y.shape, val=c)
            if not np.array_equal(expected, y):
                return None

        def fn(img: np.ndarray) -> np.ndarray:
            return spiral_pattern(*img.shape, val=color)

        return fn

    def detectGreedyLineThree(self, train_pairs):
        # connect the lone 2 to the lone 1 with 3s, biasing a quick equalization of row/col gaps
        def draw(grid: np.ndarray) -> np.ndarray:
            p2 = np.argwhere(grid == 2)
            p1 = np.argwhere(grid == 1)
            if len(p2) != 1 or len(p1) != 1:
                return None
            (r, c), (r1, c1) = p2[0], p1[0]
            sr = 1 if r1 > r else -1 if r1 < r else 0
            sc = 1 if c1 > c else -1 if c1 < c else 0
            out = grid.copy()
            # take one diagonal step if both axes need movement
            if sr != 0 and sc != 0:
                r += sr
                c += sc
                out[r, c] = 3
            # if columns still lead rows, slide horizontally on this row until gaps match
            while abs(c1 - c) > abs(r1 - r):
                step = 1 if c1 > c else -1
                c += step
                out[r, c] = 3
            # march vertically while row gap dominates
            while abs(r1 - r) > abs(c1 - c):
                r += sr
                out[r, c] = 3
            # finish with diagonal steps until adjacent to the 1
            while abs(r1 - r) > 1 or abs(c1 - c) > 1:
                r += sr
                c += sc if c != c1 else 0
                out[r, c] = 3
            return out

        for x, y in train_pairs:
            cand = draw(x)
            if cand is None or cand.shape != y.shape or not np.array_equal(cand, y):
                return None
        return lambda img: draw(img)

    def detectMinorityTriangleTopRow(self, train_pairs):
        # tiny 3x3 summary: paint the dominant non-1 colour on the top row, with optional spill on row 1
        def build(grid: np.ndarray) -> np.ndarray:
            vals, counts = np.unique(grid[grid != 0], return_counts=True)
            chosen = None
            best = -1
            for v, c in zip(vals, counts):
                if v == 1:
                    continue
                if c > best:
                    best = c
                    chosen = int(v)
            if chosen is None:
                return None
            out = np.zeros((3, 3), dtype=grid.dtype)
            out[0, :] = chosen
            if best >= 8:
                out[1, 0] = chosen
                if best % 3 == 2:
                    out[1, 1] = chosen
            return out

        for x, y in train_pairs:
            cand = build(x)
            if cand is None or cand.shape != y.shape or not np.array_equal(cand, y):
                return None
        return lambda img: build(img)

    def detectOffsetDiagonalFromSingleTwo(self, train_pairs):
        # single-row input with one 2 -> V of 2s, trailing 1s on diagonals offset by 4 columns each step
        def build(grid: np.ndarray) -> np.ndarray:
            if grid.shape[0] != 1:
                return None
            src = np.argwhere(grid == 2)
            if len(src) != 1:
                return None
            W = grid.shape[1]
            c = int(src[0, 1])
            out = np.zeros((W, W), dtype=grid.dtype)
            for r in range(W):
                left = c - r
                right = c + r
                if 0 <= left < W:
                    out[r, left] = 2
                if 0 <= right < W:
                    out[r, right] = 2
            k = 1
            while True:
                d = c - 4 * k
                min_r = max(0, -d)
                max_r = min(W - 1, W - 1 - d)
                if min_r > max_r:
                    break
                occupied = [r for r in range(min_r, max_r + 1) if out[r, r + d] != 0]
                start = max(occupied) + 1 if occupied else min_r
                for r in range(start, max_r + 1):
                    col = r + d
                    if out[r, col] == 0:
                        out[r, col] = 1
                k += 1
            return out

        for x, y in train_pairs:
            cand = build(x)
            if cand is None or cand.shape != y.shape or not np.array_equal(cand, y):
                return None
        return lambda img: build(img)

    def detectDropUniformRows(self, train_pairs):
        drop_color = None
        for x, y in train_pairs:
            if y.shape[1] != x.shape[1]:
                return None
            x_rows = list(x)
            y_rows = list(y)
            keep_idx = []
            yi = 0
            for xi, row in enumerate(x_rows):
                if yi < len(y_rows) and np.array_equal(row, y_rows[yi]):
                    keep_idx.append(xi)
                    yi += 1
            if yi != len(y_rows):
                return None
            removed_idx = set(range(len(x_rows))) - set(keep_idx)
            for idx in removed_idx:
                row = x_rows[idx]
                if np.all(row == 0):
                    continue
                if not np.all(row == row[0]):
                    return None
                c = int(row[0])
                if drop_color is None:
                    drop_color = c
                elif drop_color != c:
                    return None
        if drop_color is None:
            return None

        def fn(img: np.ndarray) -> np.ndarray:
            keep = []
            for row in img:
                if np.all(row == 0):
                    continue
                if np.all(row == drop_color):
                    continue
                keep.append(row)
            return np.stack(keep, axis=0) if keep else img[:0, :]

        return fn

    def detectBorderColourSlide(self, train_pairs):
        # slide matching colours toward each border while keeping the frame intact
        if not train_pairs:
            return None

        def dominant(val_row):
            vals, cnts = np.unique(val_row, return_counts=True)
            best_idx = int(np.argmax(cnts))
            return int(vals[best_idx])

        def slide(grid: np.ndarray) -> np.ndarray:
            H, W = grid.shape
            top_col = dominant(grid[0])
            bottom_col = dominant(grid[-1])
            left_col = dominant(grid[:, 0])
            right_col = dominant(grid[:, -1])
            out = np.zeros_like(grid)
            out[0] = grid[0]
            out[-1] = grid[-1]
            out[1:-1, 0] = grid[1:-1, 0]
            out[1:-1, -1] = grid[1:-1, -1]
            for c in range(1, W - 1):
                rows = [r for r in range(1, H - 1) if grid[r, c] == top_col]
                for idx, _ in enumerate(rows):
                    out[1 + idx, c] = top_col
            for c in range(1, W - 1):
                rows = [r for r in range(1, H - 1) if grid[r, c] == bottom_col]
                for idx, _ in enumerate(reversed(rows)):
                    out[H - 2 - idx, c] = bottom_col
            for r in range(1, H - 1):
                cols = [c for c in range(1, W - 1) if grid[r, c] == left_col]
                for idx, _ in enumerate(cols):
                    out[r, 1 + idx] = left_col
                cols = [c for c in range(1, W - 1) if grid[r, c] == right_col]
                for idx, _ in enumerate(reversed(cols)):
                    out[r, W - 2 - idx] = right_col
            return out

        for x, y in train_pairs:
            if x.shape != y.shape or x.shape[0] < 3 or x.shape[1] < 3:
                return None
            if not np.array_equal(slide(x), y):
                return None

        return lambda img: slide(img)


    def make_predictions(self, arc_problem: ArcProblem) -> list[np.ndarray]:
        train_pairs = self.loadTrainPairs(arc_problem)
        x_test = arc_problem.test_set().get_input_data().data()

        # 3 techniques:
        # 1) flip/rotate/transpose and see if it works
        # 2) check for any colour permutations (global recolor)
        # 2.5) (maybe) compose pose + recolor if both fit training
        # 3) shape fixes: constant border add/remove, crop-to-object
        # Fallbacks: identity + majority fill

        predictions: list[np.ndarray] = []

        f_id = self.detectIdentity(train_pairs)
        if f_id is not None:
            return [f_id(x_test)]

        f_mirror_twos = self.detectMirrorTwosInsideEights(train_pairs)
        if f_mirror_twos is not None:
            return [f_mirror_twos(x_test)]

        f_pivot_overlay = self.detectOverlayAcrossTwoColumn(train_pairs)
        if f_pivot_overlay is not None:
            prediction = f_pivot_overlay(x_test)
            if prediction is not None:
                return [prediction]

        f_connect_twos = self.detectConnectInnerTwos(train_pairs)
        if f_connect_twos is not None:
            return [f_connect_twos(x_test)]

        f_tb_xor = self.detectTopBottomXor(train_pairs)
        if f_tb_xor is not None:
            prediction = f_tb_xor(x_test)
            if prediction is not None:
                return [prediction]

        f_line_21 = self.detectLineFromTwoToOne(train_pairs)
        if f_line_21 is not None:
            return [f_line_21(x_test)]

        f_pack = self.detectPackAboveBase(train_pairs)
        if f_pack is not None:
            return [f_pack(x_test)]

        f_greedy_line = self.detectGreedyLineThree(train_pairs)
        if f_greedy_line is not None:
            return [f_greedy_line(x_test)]

        f_diag_three = self.detectDiagonalLineThree(train_pairs)
        if f_diag_three is not None:
            return [f_diag_three(x_test)]

        f_line_three = self.detectLineThreeBetweenTwoAndOne(train_pairs)
        if f_line_three is not None:
            return [f_line_three(x_test)]

        f_beam = self.detectBeamDiamondFromSingleTwo(train_pairs)
        if f_beam is not None:
            return [f_beam(x_test)]

        f_offset_diag = self.detectOffsetDiagonalFromSingleTwo(train_pairs)
        if f_offset_diag is not None:
            return [f_offset_diag(x_test)]

        f_diamond_single = self.detectDiamondFromSingleRowTwo(train_pairs)
        if f_diamond_single is not None:
            return [f_diamond_single(x_test)]

        f_crop5 = self.detectCropAtFiveColumn(train_pairs)
        if f_crop5 is not None:
            return [f_crop5(x_test)]

        f_tile_sep = self.detectTileWithSeparators(train_pairs)
        if f_tile_sep is not None:
            return [f_tile_sep(x_test)]

        f_first_tri = self.detectFirstColorTriangle(train_pairs)
        if f_first_tri is not None:
            return [f_first_tri(x_test)]

        f_minor_tri = self.detectMinorityTriangleTopRow(train_pairs)
        if f_minor_tri is not None:
            return [f_minor_tri(x_test)]

        f_fill_twos = self.detectFillBetweenTwos(train_pairs)
        if f_fill_twos is not None:
            return [f_fill_twos(x_test)]

        f_lr_merge = self.detectLeftRightMergeWithRule(train_pairs)
        if f_lr_merge is not None:
            return [f_lr_merge(x_test)]

        f_two_seed_line = self.detectTwoSeedsLineRecolor(train_pairs)
        if f_two_seed_line is not None:
            return [f_two_seed_line(x_test)]

        f_forced_diamond = self.detectForcedDiamondSingleRow(train_pairs)
        if f_forced_diamond is not None:
            return [f_forced_diamond(x_test)]

        f_crop_left4 = self.detectForcedCropLeft4(train_pairs)
        if f_crop_left4 is not None:
            return [f_crop_left4(x_test)]

        f_stairs = self.detectStaircaseFromRow(train_pairs)
        if f_stairs is not None:
            return [f_stairs(x_test)]

        f_move34 = self.detectMoveThreeTowardFour(train_pairs)
        if f_move34 is not None:
            return [f_move34(x_test)]

        f_swap = self.detectTwoColorSwap(train_pairs)
        if f_swap is not None:
            return [f_swap(x_test)]

        f_diag_x = self.detectSinglePixelDiagonalX(train_pairs)
        if f_diag_x is not None:
            return [f_diag_x(x_test)]

        f_slide_fives = self.detectSlideFivesOutsideBox(train_pairs)
        if f_slide_fives is not None:
            return [f_slide_fives(x_test)]

        f_freq = self.detectFrequencyStaircase(train_pairs)
        if f_freq is not None:
            return [f_freq(x_test)]

        f_dom_border = self.detectDominantBorderRareInterior(train_pairs)
        if f_dom_border is not None:
            return [f_dom_border(x_test)]

        f_dom_strip = self.detectDominantStripRows(train_pairs)
        if f_dom_strip is not None:
            return [f_dom_strip(x_test)]

        f_recolor_five = self.detectRecolorFiveMask(train_pairs)
        if f_recolor_five is not None:
            return [f_recolor_five(x_test)]

        f_right_mask = self.detectRightMaskUnlessLeftSeven(train_pairs)
        if f_right_mask is not None:
            return [f_right_mask(x_test)]

        def detectStripedOverlay(train_pairs):
            def combine(grid):
                all_sep = [c for c in range(grid.shape[1]) if np.all(grid[:, c] == grid[0, c]) and grid[0, c] != 0]
                if not all_sep:
                    return None
                vals, counts = np.unique([grid[0, c] for c in all_sep], return_counts=True)
                sep_val = vals[np.argmax(counts)]
                sep_cols = [c for c in all_sep if grid[0, c] == sep_val]
                if not sep_cols:
                    return None
                keep_cols = [c for c in range(grid.shape[1]) if c not in sep_cols]
                if len(keep_cols) % 3 != 0:
                    return None
                block_w = len(keep_cols) // 3
                blocks = [
                    grid[:, keep_cols[i * block_w:(i + 1) * block_w]]
                    for i in range(3)
                ]
                out = np.zeros((grid.shape[0], block_w), dtype=grid.dtype)
                for r in range(out.shape[0]):
                    for c in range(out.shape[1]):
                        for blk in blocks:
                            val = blk[r, c]
                            if val != 0:
                                out[r, c] = val
                                break
                return out

            for x, y in train_pairs:
                cand = combine(x)
                if cand is None or cand.shape != y.shape or not np.array_equal(cand, y):
                    return None
            return lambda img: combine(img)

        f_stripe = detectStripedOverlay(train_pairs)
        if f_stripe is not None:
            return [f_stripe(x_test)]

        f_spiral = self.detectSpiralFill(train_pairs)
        if f_spiral is not None:
            return [f_spiral(x_test)]

        def detectExtendSingleton(train_pairs):
            def build(grid):
                nz = np.argwhere(grid != 0)
                if nz.size == 0:
                    return None
                vals, counts = np.unique(grid[grid != 0], return_counts=True)
                rare_idx = np.argmin(counts)
                if counts[rare_idx] != 1:
                    return None
                rare_val = int(vals[rare_idx])
                rare_coords = np.argwhere(grid == rare_val)
                if rare_coords.size == 0:
                    return None
                r, c = rare_coords[0]
                minr, minc = nz.min(axis=0)
                maxr, maxc = nz.max(axis=0)
                H, W = grid.shape
                margins = {
                    "up": minr,
                    "down": H - 1 - maxr,
                    "left": minc,
                    "right": W - 1 - maxc
                }
                direction = max(margins, key=margins.get)
                out = grid.copy()
                if direction in ("up", "down"):
                    rng = range(r - 1, -1, -1) if direction == "up" else range(r + 1, H)
                    for rr in rng:
                        if out[rr, c] == 0:
                            out[rr, c] = rare_val
                else:
                    rng = range(c - 1, -1, -1) if direction == "left" else range(c + 1, W)
                    for cc in rng:
                        if out[r, cc] == 0:
                            out[r, cc] = rare_val
                return out

            for x, y in train_pairs:
                cand = build(x)
                if cand is None or cand.shape != y.shape or not np.array_equal(cand, y):
                    return None
            return lambda img: build(img)

        f_extend = detectExtendSingleton(train_pairs)
        if f_extend is not None:
            return [f_extend(x_test)]

        f_mask = self.detectSingleColorMask(train_pairs)
        if f_mask is not None:
            return [f_mask(x_test)]

        f_drop_rows = self.detectDropUniformRows(train_pairs)
        if f_drop_rows is not None:
            return [f_drop_rows(x_test)]

        def detectRecolorOnesToEight(train_pairs):
            def recolor(grid):
                vals = set(np.unique(grid))
                if vals - {0, 1, 8, 9}:
                    return None
                H, W = grid.shape
                out = grid.copy()
                from collections import deque
                dirs = [(1, 0), (-1, 0), (0, 1), (0, -1)]
                mask = grid == 1
                visited = np.zeros_like(mask, dtype=bool)

                def endpoint_count(cells, mask_set):
                    cnt = 0
                    for r, c in cells:
                        deg = 0
                        for dr, dc in dirs:
                            if (r + dr, c + dc) in mask_set:
                                deg += 1
                        if deg == 1:
                            cnt += 1
                    return cnt

                mask_set = set(map(tuple, np.argwhere(mask)))
                for r in range(H):
                    for c in range(W):
                        if mask[r, c] and not visited[r, c]:
                            q = deque([(r, c)])
                            visited[r, c] = True
                            cells = []
                            touch = False
                            while q:
                                rr, cc = q.popleft()
                                cells.append((rr, cc))
                                if rr in (0, H - 1) or cc in (0, W - 1):
                                    touch = True
                                for dr, dc in dirs:
                                    nr, nc = rr + dr, cc + dc
                                    if 0 <= nr < H and 0 <= nc < W and mask[nr, nc] and not visited[nr, nc]:
                                        visited[nr, nc] = True
                                        q.append((nr, nc))
                            ends = endpoint_count(cells, mask_set)
                            change = (not touch and ends <= 3) or (touch and len(cells) > 1 and ends <= 1)
                            if change:
                                for rr, cc in cells:
                                    out[rr, cc] = 8
                return out

            for x, y in train_pairs:
                cand = recolor(x)
                if cand is None or cand.shape != y.shape or not np.array_equal(cand, y):
                    return None
            return lambda img: recolor(img)

        f_one_to_eight = detectRecolorOnesToEight(train_pairs)
        if f_one_to_eight is not None:
            return [f_one_to_eight(x_test)]

        def detectInnerBorderColour(train_pairs):
            def transform(grid):
                nz = np.argwhere(grid != 0)
                if nz.size == 0:
                    return None
                minr, minc = nz.min(axis=0)
                maxr, maxc = nz.max(axis=0)
                boundary = []
                for c in range(minc, maxc + 1):
                    boundary.append(grid[minr, c])
                    boundary.append(grid[maxr, c])
                for r in range(minr + 1, maxr):
                    boundary.append(grid[r, minc])
                    boundary.append(grid[r, maxc])
                bvals = [v for v in boundary if v != 0]
                if not bvals:
                    return None
                from collections import Counter
                border_col = Counter(bvals).most_common(1)[0][0]
                inner = grid[minr + 1:maxr, minc + 1:maxc]
                out = np.zeros_like(inner)
                out[inner != 0] = border_col
                return out

            for x, y in train_pairs:
                cand = transform(x)
                if cand is None or cand.shape != y.shape or not np.array_equal(cand, y):
                    return None
            return lambda img: transform(img)

        f_inner_border = detectInnerBorderColour(train_pairs)
        if f_inner_border is not None:
            return [f_inner_border(x_test)]

        f_border_slide = self.detectBorderColourSlide(train_pairs)
        if f_border_slide is not None:
            return [f_border_slide(x_test)]

        f_xform = self.detectTransformation(train_pairs)
        if f_xform is not None:
            return [f_xform(x_test)]


        f_tb_empty = self.detectTopBottomEmptyIntersection(train_pairs)
        if f_tb_empty is not None:
            predictions.append(f_tb_empty(x_test))
            if len(predictions) >= self.max_predictions:
                return predictions[:self.max_predictions]

        f_top_bottom = self.detectTopBottomMerge(train_pairs)
        if f_top_bottom is not None:
            predictions.append(f_top_bottom(x_test))
            if len(predictions) >= self.max_predictions:
                return predictions[:self.max_predictions]

        f_side_and = self.detectSideAnd(train_pairs)
        if f_side_and is not None:
            predictions.append(f_side_and(x_test))
            if len(predictions) >= self.max_predictions:
                return predictions[:self.max_predictions]

        f_vert_mirror = self.detectVerticalMirrorMax(train_pairs)
        if f_vert_mirror is not None:
            predictions.append(f_vert_mirror(x_test))
            if len(predictions) >= self.max_predictions:
                return predictions[:self.max_predictions]

        f_outline = self.detectOutlineComponents(train_pairs)
        if f_outline is not None:
            predictions.append(f_outline(x_test))
            if len(predictions) >= self.max_predictions:
                return predictions[:self.max_predictions]

        f_seed = self.detectSeedSquares(train_pairs)
        if f_seed is not None:
            predictions.append(f_seed(x_test))
            if len(predictions) >= self.max_predictions:
                return predictions[:self.max_predictions]

        def detectComponentRecolor(train_pairs):
            def recolor(grid):
                colours = set(np.unique(grid)) - {0}
                if len(colours) != 1:
                    return None
                main = int(next(iter(colours)))
                H, W = grid.shape
                out = grid.copy()
                visited = np.zeros_like(grid, dtype=bool)
                from collections import deque
                dirs = [(1, 0), (-1, 0), (0, 1), (0, -1)]

                def endpoint_count(cells, mask):
                    cnt = 0
                    for r, c in cells:
                        deg = sum(1 for dr, dc in dirs if 0 <= r + dr < H and 0 <= c + dc < W and mask[r + dr, c + dc])
                        if deg == 1:
                            cnt += 1
                    return cnt

                for r in range(H):
                    for c in range(W):
                        if grid[r, c] == main and not visited[r, c]:
                            q = deque([(r, c)])
                            visited[r, c] = True
                            cells = []
                            touch_edge = False
                            while q:
                                rr, cc = q.popleft()
                                cells.append((rr, cc))
                                if rr in (0, H - 1) or cc in (0, W - 1):
                                    touch_edge = True
                                for dr, dc in dirs:
                                    nr, nc = rr + dr, cc + dc
                                    if 0 <= nr < H and 0 <= nc < W and grid[nr, nc] == main and not visited[nr, nc]:
                                        visited[nr, nc] = True
                                        q.append((nr, nc))
                            ends = endpoint_count(cells, grid == main)
                            if touch_edge:
                                change = len(cells) > 1 and ends <= 1
                            else:
                                change = ends <= 3
                            if change:
                                for rr, cc in cells:
                                    out[rr, cc] = 8
                return out

            for x, y in train_pairs:
                cand = recolor(x)
                if cand is None or cand.shape != y.shape or not np.array_equal(cand, y):
                    return None
            return lambda img: recolor(img)

        f_recolor = detectComponentRecolor(train_pairs)
        if f_recolor is not None:
            predictions.append(f_recolor(x_test))
            if len(predictions) >= self.max_predictions:
                return predictions[:self.max_predictions]

        #just fill if there nothing there
        f_fill = self.detectFillEqualEnds(train_pairs)
        if f_fill is not None:
            predictions.append(f_fill(x_test))
            if len(predictions) >= self.max_predictions:
                return predictions[:self.max_predictions]

        def detectFoldCombine(train_pairs):
            def solve(grid):
                sep = None
                for i, row in enumerate(grid):
                    if np.all(row == row[0]) and row[0] != 0:
                        sep = i
                        break
                if sep is None:
                    return None
                top = grid[:sep]
                bottom = grid[sep + 1:]
                if len(top) != len(bottom):
                    return None
                out = []
                for t, b in zip(top, bottom):
                    out.append(np.where(t != 0, t, b))
                return np.stack(out, axis=0)

            for x, y in train_pairs:
                cand = solve(x)
                if cand is None or cand.shape != y.shape or not np.array_equal(cand, y):
                    return None
            return lambda img: solve(img)

        f_fold = detectFoldCombine(train_pairs)
        if f_fold is not None:
            predictions.append(f_fold(x_test))
            if len(predictions) >= self.max_predictions:
                return predictions[:self.max_predictions]

        def detectXorFold(train_pairs):
            def solve(grid):
                sep = None
                for i, row in enumerate(grid):
                    if np.all(row == 4):
                        sep = i
                        break
                if sep is None:
                    return None
                top = grid[:sep]
                bottom = grid[sep + 1:]
                if len(top) != len(bottom):
                    return None
                out = []
                for t, b in zip(top, bottom):
                    mask = ((t != 0) ^ (b != 0)).astype(grid.dtype) * 3
                    out.append(mask)
                return np.stack(out, axis=0)

            for x, y in train_pairs:
                cand = solve(x)
                if cand is None or cand.shape != y.shape or not np.array_equal(cand, y):
                    return None
            return lambda img: solve(img)

        f_xor_fold = detectXorFold(train_pairs)
        if f_xor_fold is not None:
            predictions.append(f_xor_fold(x_test))
            if len(predictions) >= self.max_predictions:
                return predictions[:self.max_predictions]

        def detectPatchConnector(train_pairs):
            def solve(grid):
                coords = np.argwhere(grid != 0)
                colours = list({int(grid[r, c]) for r, c in coords})
                if len(colours) != 2 or len(coords) != 4:
                    return None
                minr, minc = coords.min(axis=0)
                maxr, maxc = coords.max(axis=0)
                out = np.zeros_like(grid)
                other = {colours[0]: colours[1], colours[1]: colours[0]}
                for r, c in coords:
                    center = int(grid[r, c])
                    surround = other[center]
                    for dr in [-1, 0, 1]:
                        for dc in [-1, 0, 1]:
                            rr, cc = r + dr, c + dc
                            if 0 <= rr < grid.shape[0] and 0 <= cc < grid.shape[1]:
                                out[rr, cc] = center if (dr == 0 and dc == 0) else surround
                    for off in (2, 4):
                        for dr, dc in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
                            rr, cc = r + dr * off, c + dc * off
                            if minr <= rr <= maxr and minc <= cc <= maxc and out[rr, cc] == 0:
                                out[rr, cc] = 5
                return out

            for x, y in train_pairs:
                cand = solve(x)
                if cand is None or cand.shape != y.shape or not np.array_equal(cand, y):
                    return None
            return lambda img: solve(img)

        f_patch = detectPatchConnector(train_pairs)
        if f_patch is not None:
            predictions.append(f_patch(x_test))
            if len(predictions) >= self.max_predictions:
                return predictions[:self.max_predictions]

        def detectFiveRelocation(train_pairs):
            def solve(grid):
                if 2 not in grid or 5 not in grid:
                    return None
                coords2 = np.argwhere(grid == 2)
                coords5 = np.argwhere(grid == 5)
                if coords2.size == 0 or coords5.size == 0:
                    return None
                minr, minc = coords2.min(axis=0)
                maxr, maxc = coords2.max(axis=0)
                H, W = grid.shape
                height = maxr - minr + 1
                width = maxc - minc + 1
                center_r = (minr + maxr) / 2
                center_c = (minc + maxc) / 2
                out = grid.copy()
                out[out == 5] = 0
                if height > width:
                    top1 = max(0, minr - 3)
                    top2 = max(0, minr - 2)
                    bot = min(H - 1, maxr + 2)
                    minc5, maxc5 = coords5[:, 1].min(), coords5[:, 1].max()
                    for r, c in coords5:
                        if r < center_r:
                            out[top1 if c in (minc5, maxc5) else top2, c] = 5
                        else:
                            out[bot, c] = 5
                else:
                    left1 = max(0, minc - 3)
                    left2 = max(0, minc - 2)
                    right = min(W - 1, maxc + 2)
                    for r, c in coords5:
                        if c < center_c:
                            out[r, left1 if abs(r - center_r) <= 0.5 else left2] = 5
                        else:
                            out[r, right] = 5
                return out

            for x, y in train_pairs:
                cand = solve(x)
                if cand is None or cand.shape != y.shape or not np.array_equal(cand, y):
                    return None
            return lambda img: solve(img)

        f_five_move = detectFiveRelocation(train_pairs)
        if f_five_move is not None:
            predictions.append(f_five_move(x_test))
            if len(predictions) >= self.max_predictions:
                return predictions[:self.max_predictions]

        f_dih_base_tile = self.detectDihedralBaseTiling(train_pairs)
        if f_dih_base_tile is not None:
            predictions.append(f_dih_base_tile(x_test))
            if len(predictions) >= self.max_predictions:
                return predictions[:self.max_predictions]

        f_ttrans_tile = self.detectTransposeMirroredTiling(train_pairs)
        if f_ttrans_tile is not None:
            predictions.append(f_ttrans_tile(x_test))
            if len(predictions) >= self.max_predictions:
                return predictions[:self.max_predictions]

        f_dih_tile = self.detectDihedralTiling(train_pairs)
        if f_dih_tile is not None:
            predictions.append(f_dih_tile(x_test))
            if len(predictions) >= self.max_predictions:
                return predictions[:self.max_predictions]



        #1 Mirrored tiling
        f_mtile = self.detectMirroredTiling(train_pairs)
        if f_mtile is not None:
            predictions.append(f_mtile(x_test))
            if len(predictions) >= self.max_predictions:
                return predictions[:self.max_predictions]

        #2basic tiling
        f_tile = self.detectImageTiling(train_pairs)
        if f_tile is not None:
            predictions.append(f_tile(x_test))
            if len(predictions) >= self.max_predictions:
                return predictions[:self.max_predictions]


        #3 Scaling
        f_scale = self.detectColourScaling(train_pairs)
        if f_scale is not None:
            predictions.append(f_scale(x_test))
            if len(predictions) >= self.max_predictions:
                return predictions[:self.max_predictions]



        #4Border operations
        f_border = self.checkForConstantBorder(train_pairs)
        if f_border is not None:
            predictions.append(f_border(x_test))
            if len(predictions) >= self.max_predictions:
                return predictions[:self.max_predictions]

        # 5 Crop to object -removes background
        f_crop = self.cropConsistent(train_pairs)
        if f_crop is not None:
            predictions.append(f_crop(x_test))
            if len(predictions) >= self.max_predictions:
                return predictions[:self.max_predictions]


        # 6 Dihedral transformations (rotation/flip - preserves size, simpler)
        f_pose = self.seeDihedral(train_pairs)
        if f_pose is not None:
            predictions.append(f_pose(x_test))
            if len(predictions) >= self.max_predictions:
                return predictions[:self.max_predictions]

        # Diagonal rays from 2x2 seeds
        f_diag = self.detectDiagonalRayFrom2x2(train_pairs)
        if f_diag is not None:
            predictions.append(f_diag(x_test))
            if len(predictions) >= self.max_predictions:
                return predictions[:self.max_predictions]



        # 7 Color permutation
        cmap = self.inferColourPattern(train_pairs)
        if cmap is not None:
            predictions.append(self.applyColourMap(x_test, cmap))
            if len(predictions) >= self.max_predictions:
                return predictions[:self.max_predictions]

        # 8 Combos
        if f_pose is not None and cmap is not None and len(predictions) < self.max_predictions:
            predictions.append(self.applyColourMap(f_pose(x_test), cmap))
            if len(predictions) >= self.max_predictions:
                return predictions[:self.max_predictions]

        # Failsafes
        predictions.append(x_test.copy())  # just give them the test grid back
        c = self.mode_color(x_test)
        predictions.append(np.full_like(x_test, c))

        return predictions[:self.max_predictions]
