import logging
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class QuintilePortfolioConstructor:
    """
    Converts raw ST-GNN scores into target portfolio weights using
    a long/short quintile strategy with optional sector-neutrality constraints.
    """

    def __init__(
        self,
        num_quantiles: int = 5,
        gross_exposure: float = 2.0,
        net_exposure_target: float = 0.0,
        sector_neutrality_limit: float = 0.02,
        sector_map: dict = None,
        max_position_weight: float | None = None,
    ):
        if gross_exposure < 0:
            raise ValueError(f"gross_exposure must be non-negative, got {gross_exposure}")
        if abs(net_exposure_target) > gross_exposure:
            raise ValueError(
                f"|net_exposure_target| ({abs(net_exposure_target)}) cannot exceed "
                f"gross_exposure ({gross_exposure})"
            )
        if max_position_weight is not None:
            max_position_weight = float(max_position_weight)
            if not np.isfinite(max_position_weight) or max_position_weight <= 0.0:
                raise ValueError(
                    f"max_position_weight must be positive, got {max_position_weight}"
                )
        self.num_quantiles = num_quantiles
        self.gross_exposure = float(gross_exposure)
        self.net_exposure_target = float(net_exposure_target)
        self.sector_neutrality_limit = float(sector_neutrality_limit)
        # sector_map: {ticker: "Technology", ...}
        self.sector_map = sector_map or {}
        self.max_position_weight = max_position_weight

    def construct_weights(self, scores: np.ndarray, tickers: list) -> dict:
        """
        Convert raw ST-GNN scores into target portfolio weights.

        Args:
            scores: Array of predicted scores, one per stock.
            tickers: List of ticker symbols corresponding to scores.
        Returns:
            Dictionary of {ticker: weight} where sum(|w|) ≈ gross_exposure
            and sum(w) ≈ net_exposure_target (subject to sector-neutrality feasibility).
        """
        if len(scores) != len(tickers):
            raise ValueError(
                f"Score length ({len(scores)}) doesn't match ticker length ({len(tickers)})"
            )

        score_series = pd.Series(scores, index=tickers)

        # Rank: 1 = highest predicted score, N = lowest
        ranks = score_series.rank(method='first', ascending=False)
        total_valid = len(score_series)

        q_size = max(1, total_valid // self.num_quantiles)

        longs = ranks[ranks <= q_size].index.tolist()
        shorts = ranks[ranks > (total_valid - q_size)].index.tolist()

        target_long = (self.gross_exposure + self.net_exposure_target) / 2.0
        target_short = (self.gross_exposure - self.net_exposure_target) / 2.0

        long_weight_per_stock = target_long / len(longs) if len(longs) > 0 else 0.0
        short_weight_per_stock = -target_short / len(shorts) if len(shorts) > 0 else 0.0

        weights = {t: 0.0 for t in tickers}
        for t in longs:
            weights[t] = long_weight_per_stock
        for t in shorts:
            weights[t] = short_weight_per_stock

        # Apply sector-neutrality constraint if sector_map is available
        if self.sector_map:
            weights = self._apply_sector_neutrality(weights)
        elif self.max_position_weight is not None:
            weights = self._apply_position_cap(weights)

        return weights

    def _clip_position_weights(self, weights: dict) -> dict:
        """Clip each stock weight to [-max_position_weight, max_position_weight]."""
        cap = self.max_position_weight
        if cap is None:
            return weights
        for t, w in weights.items():
            if w > cap:
                weights[t] = cap
            elif w < -cap:
                weights[t] = -cap
        return weights

    def _positions_within_cap(self, weights: dict, tol: float) -> bool:
        if self.max_position_weight is None:
            return True
        cap = self.max_position_weight + tol
        return all(abs(w) <= cap for w in weights.values())

    def _apply_position_cap(self, weights: dict, tol: float = 1e-12) -> dict:
        """
        Clip weights to ±max_position_weight and shrink the excess side when
        needed so total net exposure stays at net_exposure_target if feasible.
        """
        weights = self._clip_position_weights(dict(weights))
        total_long = sum(w for w in weights.values() if w > 0.0)
        total_short = sum(-w for w in weights.values() if w < 0.0)
        current_net = total_long - total_short
        target_net = self.net_exposure_target

        if current_net > target_net + tol and total_long > 0.0:
            scale = max(0.0, total_short + target_net) / total_long
            for t, w in weights.items():
                if w > 0.0:
                    weights[t] = w * scale
        elif current_net < target_net - tol and total_short > 0.0:
            scale = max(0.0, total_long - target_net) / total_short
            for t, w in weights.items():
                if w < 0.0:
                    weights[t] = w * scale

        return weights

    def _rescale_side_capped(
        self, weights: dict, target: float, is_long: bool
    ) -> dict:
        """
        Rescale active weights on one side toward target while capping each
        stock at max_position_weight, redistributing clipped weight to uncapped
        positions on the same side.
        """
        cap = self.max_position_weight
        sign = 1.0 if is_long else -1.0
        active = [t for t, w in weights.items() if (w > 0.0 if is_long else w < 0.0)]
        if not active:
            return weights
        if target <= 0.0:
            for t in active:
                weights[t] = 0.0
            return weights

        total = sum(abs(weights[t]) for t in active)
        if total <= 0.0:
            return weights

        if total >= target:
            scale = target / total
            for t in active:
                weights[t] = sign * min(cap, abs(weights[t]) * scale)
            return weights

        if len(active) * cap <= target:
            for t in active:
                weights[t] = sign * cap
            return weights

        capped = set()
        for t in active:
            if abs(weights[t]) >= cap:
                weights[t] = sign * cap
                capped.add(t)

        while True:
            free = [t for t in active if t not in capped]
            if not free:
                break
            remaining = target - len(capped) * cap
            if remaining <= 0.0:
                for t in free:
                    weights[t] = 0.0
                break
            free_sum = sum(abs(weights[t]) for t in free)
            if free_sum <= 0.0:
                break
            scale = remaining / free_sum
            newly_capped = []
            for t in free:
                if abs(weights[t]) * scale >= cap:
                    weights[t] = sign * cap
                    newly_capped.append(t)
            if not newly_capped:
                for t in free:
                    weights[t] = sign * min(cap, abs(weights[t]) * scale)
                break
            capped.update(newly_capped)

        return weights

    def _clamp_sectors_multiplicative(self, weights: dict, sector_tickers: dict) -> dict:
        """
        Scale down the overweight side in each violating sector multiplicatively.
        Using a non-negative scale factor in [0, 1) guarantees no position flips sign.
        """
        limit = self.sector_neutrality_limit
        for tickers_in_sector in sector_tickers.values():
            long_sum = sum(weights[t] for t in tickers_in_sector if weights[t] > 0.0)
            short_sum = sum(-weights[t] for t in tickers_in_sector if weights[t] < 0.0)
            net_exp = long_sum - short_sum

            if net_exp > limit and long_sum > 0.0:
                target_sector_long = max(0.0, short_sum + limit)
                scale = target_sector_long / long_sum
                for t in tickers_in_sector:
                    if weights[t] > 0.0:
                        weights[t] *= scale
            elif net_exp < -limit and short_sum > 0.0:
                target_sector_short = max(0.0, long_sum + limit)
                scale = target_sector_short / short_sum
                for t in tickers_in_sector:
                    if weights[t] < 0.0:
                        weights[t] *= scale
        return weights

    def _sectors_within_limit(self, weights: dict, sector_tickers: dict, tol: float) -> bool:
        limit = self.sector_neutrality_limit + tol
        for tickers_in_sector in sector_tickers.values():
            net_exp = sum(weights[t] for t in tickers_in_sector)
            if abs(net_exp) > limit:
                return False
        return True

    def _project_single_sided_sectors(
        self,
        weights: dict,
        sector_tickers: dict,
        target_long: float,
        target_short: float,
        tol: float,
    ) -> tuple[dict, int]:
        """
        Shrink single-sided sectors multiplicatively when their combined exposure
        exceeds what remaining sectors can offset under ±sector_neutrality_limit
        while still achieving net_exposure_target. Returns (weights, mixed_count).
        """
        limit = self.sector_neutrality_limit
        mixed_count = 0
        long_only_sectors = []
        short_only_sectors = []
        long_only_sum = 0.0
        short_only_sum = 0.0

        for ts in sector_tickers.values():
            l_sum = sum(weights[t] for t in ts if weights[t] > 0.0)
            s_sum = sum(-weights[t] for t in ts if weights[t] < 0.0)
            if l_sum > 0.0 and s_sum > 0.0:
                mixed_count += 1
            elif l_sum > 0.0:
                long_only_sectors.append(ts)
                long_only_sum += l_sum
            elif s_sum > 0.0:
                short_only_sectors.append(ts)
                short_only_sum += s_sum

        max_long_only = max(
            0.0,
            min(target_long, self.net_exposure_target + mixed_count * limit + short_only_sum),
        )
        if long_only_sum > max_long_only + tol and long_only_sum > 0.0:
            scale = max_long_only / long_only_sum
            for ts in long_only_sectors:
                for t in ts:
                    if weights[t] > 0.0:
                        weights[t] *= scale
            long_only_sum = max_long_only

        max_short_only = max(
            0.0,
            min(target_short, -self.net_exposure_target + mixed_count * limit + long_only_sum),
        )
        if short_only_sum > max_short_only + tol and short_only_sum > 0.0:
            scale = max_short_only / short_only_sum
            for ts in short_only_sectors:
                for t in ts:
                    if weights[t] < 0.0:
                        weights[t] *= scale

        return weights, mixed_count

    def _rebalance_net_exposure_within_limits(
        self, weights: dict, sector_tickers: dict, tol: float
    ) -> dict:
        """
        Scale down the excess side per sector within each sector's safe slack so
        total net exposure moves toward net_exposure_target without flipping any
        weight's sign or violating ±sector_neutrality_limit.
        """
        total_long = sum(w for w in weights.values() if w > 0.0)
        total_short = sum(-w for w in weights.values() if w < 0.0)
        desired_diff = self.net_exposure_target
        current_diff = total_long - total_short
        limit = self.sector_neutrality_limit

        if current_diff > desired_diff + tol and total_long > 0.0:
            excess = current_diff - desired_diff
            reducible = []
            total_reducible = 0.0
            for ts in sector_tickers.values():
                l_sum = sum(weights[t] for t in ts if weights[t] > 0.0)
                s_sum = sum(-weights[t] for t in ts if weights[t] < 0.0)
                min_l = max(0.0, s_sum - limit)
                slack = max(0.0, l_sum - min_l)
                if slack > 0.0 and l_sum > 0.0:
                    reducible.append((ts, l_sum, slack))
                    total_reducible += slack
            if total_reducible > 0.0:
                frac = min(1.0, excess / total_reducible)
                for ts, l_sum, slack in reducible:
                    scale = max(0.0, (l_sum - frac * slack) / l_sum)
                    for t in ts:
                        if weights[t] > 0.0:
                            weights[t] *= scale
        elif current_diff < desired_diff - tol and total_short > 0.0:
            excess = desired_diff - current_diff
            reducible = []
            total_reducible = 0.0
            for ts in sector_tickers.values():
                l_sum = sum(weights[t] for t in ts if weights[t] > 0.0)
                s_sum = sum(-weights[t] for t in ts if weights[t] < 0.0)
                min_s = max(0.0, l_sum - limit)
                slack = max(0.0, s_sum - min_s)
                if slack > 0.0 and s_sum > 0.0:
                    reducible.append((ts, s_sum, slack))
                    total_reducible += slack
            if total_reducible > 0.0:
                frac = min(1.0, excess / total_reducible)
                for ts, s_sum, slack in reducible:
                    scale = max(0.0, (s_sum - frac * slack) / s_sum)
                    for t in ts:
                        if weights[t] < 0.0:
                            weights[t] *= scale

        return weights

    def _apply_sector_neutrality(
        self, weights: dict, max_iter: int = 200, tol: float = 1e-6
    ) -> dict:
        """
        Adjust weights so that per-sector net exposure is within
        ±sector_neutrality_limit of zero without flipping any weight's sign,
        and renormalize longs/shorts to hit target gross and net exposure.
        """
        weights = dict(weights)
        sector_tickers = {}
        for ticker in weights:
            sector = self.sector_map.get(ticker, "Unknown")
            sector_tickers.setdefault(sector, []).append(ticker)

        target_long = (self.gross_exposure + self.net_exposure_target) / 2.0
        target_short = (self.gross_exposure - self.net_exposure_target) / 2.0
        has_cap = self.max_position_weight is not None
        check_tol = min(tol * 0.25, 1e-8) if has_cap else tol

        converged = False
        for _ in range(max_iter):
            if has_cap:
                weights = self._clip_position_weights(weights)
            weights = self._clamp_sectors_multiplicative(weights, sector_tickers)
            weights, mixed_count = self._project_single_sided_sectors(
                weights, sector_tickers, target_long, target_short, check_tol
            )

            total_long = sum(w for w in weights.values() if w > 0.0)
            total_short = sum(-w for w in weights.values() if w < 0.0)

            if (
                abs(total_long - target_long) <= check_tol
                and abs(total_short - target_short) <= check_tol
            ):
                converged = True
                break

            if not has_cap and mixed_count == 0 and (
                total_long < target_long - tol or total_short < target_short - tol
            ):
                break

            if has_cap:
                weights = self._rescale_side_capped(weights, target_long, is_long=True)
                weights = self._rescale_side_capped(weights, target_short, is_long=False)

                rescaled_long = sum(w for w in weights.values() if w > 0.0)
                rescaled_short = sum(-w for w in weights.values() if w < 0.0)
                if (
                    self._sectors_within_limit(weights, sector_tickers, check_tol)
                    and self._positions_within_cap(weights, check_tol)
                    and abs((rescaled_long - rescaled_short) - self.net_exposure_target)
                    <= check_tol
                    and rescaled_long + rescaled_short <= self.gross_exposure + check_tol
                ):
                    converged = True
                    break
            else:
                if target_long > 0.0 and total_long > 0.0:
                    long_scale = target_long / total_long
                    for t, w in weights.items():
                        if w > 0.0:
                            weights[t] = w * long_scale

                if target_short > 0.0 and total_short > 0.0:
                    short_scale = target_short / total_short
                    for t, w in weights.items():
                        if w < 0.0:
                            weights[t] = w * short_scale

                if self._sectors_within_limit(weights, sector_tickers, tol):
                    converged = True
                    break

        if not converged:
            if has_cap:
                weights = self._clip_position_weights(weights)
            weights = self._clamp_sectors_multiplicative(weights, sector_tickers)
            weights = self._rebalance_net_exposure_within_limits(
                weights, sector_tickers, check_tol
            )

        return weights


