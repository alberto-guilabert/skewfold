import os
from dataclasses import dataclass


@dataclass(frozen=True)
class DataLoader:
    DATA_DIR: str
    BOOK_NAME: str

    def load_surface(self, schema, sheet_name='Mid'):
        """Read with explicit axis/units/day count."""
        from .schema import load_surface
        return load_surface(os.path.join(self.DATA_DIR, self.BOOK_NAME), sheet_name, schema)

    def load_iv_table(self, SHEET_NAME: str = 'Mid'):
        """Legacy SPX layout. Use load_surface for row-level rejection records."""
        from .schema import SPX_MID_SCHEMA, MarketDataError
        surface = self.load_surface(SPX_MID_SCHEMA,SHEET_NAME)
        if surface.rejected or surface.observations.empty:
            raise MarketDataError('unusable observations in IV table',surface.rejected)
        mapping = dict(expiry='Expiry',expiration_date='Exp Date',r='Risk Free',
                       F='ImplFwd',q='Impl (Yld)',moneyness='Moneyness',market_iv='IV')
        return (surface.S0,surface.valuation_date,
                surface.observations[list(mapping)].rename(columns=mapping))
