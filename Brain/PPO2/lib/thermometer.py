from typing import List, Sequence, Tuple
import numpy as np


class PLEThermometerEncoder:
    """
    以 0 為起點之對數溫度計／分段線性分桶編碼器（Log-spaced Thermometer / PLE）
    ＋最外層 Softsign 開放尾桶：
      - 有限區間 [0->k_0, k_0->k_1, ..., k_{M-2}->k_{M-1}] 依序累加填滿至 [0, 1]；
      - 開放尾桶 excess / (k_{M-1} + excess) ∈ [0, 1)，於極端大行情下維持多項式慢衰減而不飽和。
    同時提供帳戶觀測向量（position + gain / loss / dd 三組溫度計分桶通道）之維度計算、
    語意欄位名稱與向量編碼介面。所有刻度均必須由外部 config 顯式傳入。
    """

    def __init__(self, knots: Sequence[float]):
        self.knots: Tuple[float, ...] = self.validate_knots(knots)
        self._last_knot: float = self.knots[-1]
        self._intervals: Tuple[Tuple[float, float, float], ...] = tuple(
            (prev_k, k, k - prev_k)
            for prev_k, k in zip((0.0, *self.knots[:-1]), self.knots)
        )
        self.num_bins: int = len(self.knots) + 1
        self.bin_suffixes: Tuple[str, ...] = self._build_bin_suffixes(self.knots)

    @staticmethod
    def validate_knots(knots: Sequence[float]) -> Tuple[float, ...]:
        """Validates and normalizes strictly increasing positive finite PLE knots."""
        knot_tuple = tuple(float(k) for k in knots)
        assert len(knot_tuple) >= 1, "ple_knots must contain at least one positive knot"
        prev_k = 0.0
        for k in knot_tuple:
            assert np.isfinite(k) and k > prev_k, (
                f"ple_knots must be strictly increasing positive finite floats, got {knot_tuple}"
            )
            prev_k = k
        return knot_tuple

    @staticmethod
    def format_knot_label(val: float) -> str:
        """Formats a knot boundary as an integer string when integral, else compact float."""
        return f"{int(val)}" if float(val).is_integer() else f"{val:g}"

    @classmethod
    def _build_bin_suffixes(cls, knots: Tuple[float, ...]) -> Tuple[str, ...]:
        suffixes: List[str] = []
        prev_label = "0"
        for k in knots:
            k_label = cls.format_knot_label(k)
            suffixes.append(f"{prev_label}_{k_label}s")
            prev_label = k_label
        suffixes.append(f"{prev_label}s_tail")
        return tuple(suffixes)

    @property
    def portfolio_feature_dim(self) -> int:
        """Returns 1 (position) + 3 * (len(knots) + 1) PLE portfolio feature dim."""
        return 1 + 3 * self.num_bins

    def get_bin_suffixes(self) -> List[str]:
        """Returns ordered semantic bin suffix labels (e.g. 0_2s, 2_6s, 6_18s, 18s_tail)."""
        return list(self.bin_suffixes)

    def get_portfolio_feature_names(self) -> List[str]:
        """Returns ordered semantic names for position + gain/loss/dd PLE channels."""
        return (
            ["position"]
            + [f"pnl_gain_{s}" for s in self.bin_suffixes]
            + [f"pnl_loss_{s}" for s in self.bin_suffixes]
            + [f"dd_{s}" for s in self.bin_suffixes]
        )

    def encode(self, magnitude: float) -> List[float]:
        """
        將單一非負純量幅度編碼為溫度計分桶向量（長度 = len(knots) + 1）：
          - 有限區間依序填滿至 [0, 1]；
          - 最外層開放尾桶以 Softsign excess / (k_{M-1} + excess) ∈ [0, 1) 壓縮。
        """
        m = float(magnitude)
        assert np.isfinite(m), f"PLE magnitude must be finite, got {magnitude}"
        if m <= 0.0:
            return [0.0] * self.num_bins

        bins: List[float] = []
        for prev_k, k, span in self._intervals:
            if m <= prev_k:
                bins.append(0.0)
            elif m >= k:
                bins.append(1.0)
            else:
                bins.append(float((m - prev_k) / span))

        excess = max(0.0, m - self._last_knot)
        bins.append(
            float(excess / (self._last_knot + excess)) if excess > 0.0 else 0.0
        )
        return bins

    def __call__(self, magnitude: float) -> List[float]:
        return self.encode(magnitude)

    def encode_portfolio_z(
        self,
        position: float,
        raw_pnl_z: float,
        raw_dd_z: float,
    ) -> np.ndarray:
        """
        由已標準化之 (position, raw_pnl_z, raw_dd_z) 組合帳戶觀測 PLE 向量（float32）：
          [position, pnl_gain_ple..., pnl_loss_ple..., dd_ple...]
        空倉（position <= 0.0）時嚴格回傳全零向量。
        """
        raw_pos = float(position)
        assert np.isfinite(raw_pos), f"position must be finite, got {position}"
        pos = float(np.clip(raw_pos, 0.0, 1.0))
        if pos <= 0.0:
            return np.zeros(self.portfolio_feature_dim, dtype=np.float32)

        pnl_z = float(raw_pnl_z)
        dd_z = float(raw_dd_z)
        assert np.isfinite(pnl_z), f"raw_pnl_z must be finite, got {raw_pnl_z}"
        assert np.isfinite(dd_z), f"raw_dd_z must be finite, got {raw_dd_z}"

        gain_bins = self.encode(max(0.0, pnl_z))
        loss_bins = self.encode(max(0.0, -pnl_z))
        dd_bins = self.encode(max(0.0, dd_z))
        return np.asarray([pos, *gain_bins, *loss_bins, *dd_bins], dtype=np.float32)

    def __repr__(self) -> str:
        return (
            f"PLEThermometerEncoder(knots={self.knots}, "
            f"num_bins={self.num_bins}, "
            f"portfolio_feature_dim={self.portfolio_feature_dim})"
        )
