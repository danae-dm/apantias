from __future__ import annotations

import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from dask.distributed import Client, LocalCluster

    from apantias.settings import AppSettings

_logger = logging.getLogger(__name__)


class PipelineDef:
    """Handles pipeline setup and administration."""

    def __init__(self, config: AppSettings, client: Client | None = None) -> None:
        from apantias.storage.paths import AnalysisPaths

        self.config = config
        self.paths = AnalysisPaths.from_settings(self.config.analysis)
        self._provided_client: Client | None = client
        self._internal_client: Client | None = None
        self._internal_cluster: LocalCluster | None = None

    def setup(self) -> None:
        """Setup the pipeline environment."""
        from apantias.runtime.cluster import init as _init_cluster

        if self._provided_client is None:
            self._internal_client, self._internal_cluster = _init_cluster(
                self.config.runtime.dask_temp,
                min_worker_memory_mb=self.config.runtime.min_worker_memory_mb,
                dashboard=self.config.runtime.dask_dashboard,
                use_nanny=self.config.runtime.dask_nanny,
            )

    def cleanup(self) -> None:
        """Clean up the pipeline environment."""
        if self._internal_client is not None:
            self._internal_client.close()  # type: ignore[func-returns-value]
        if self._internal_cluster is not None:
            self._internal_cluster.close()  # type: ignore[func-returns-value]

        if not self.config.analysis.keep_zarr_temp:
            path = self.paths.temp_root
            if path.is_dir():
                import shutil

                try:
                    shutil.rmtree(path)
                except OSError as exc:
                    _logger.warning("Failed to remove temp store %s: %s", path, exc)
