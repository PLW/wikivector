"""Static conformance gate; these stubs never contact a source or artifact store."""

from collections.abc import Iterator
from pathlib import Path

from tests.fakes import FakeEncoder
from wikivector.contracts import ArtifactRef, SourceSnapshot
from wikivector.protocols import ArtifactStore, Encoder, Source, SourceItem


class UnimplementedSource:
    def iter_revisions(self, snapshot: SourceSnapshot) -> Iterator[SourceItem]:
        raise NotImplementedError


class UnimplementedArtifacts:
    def publish(self, source: Path, artifact: ArtifactRef) -> None:
        raise NotImplementedError

    def restore(self, artifact: ArtifactRef, destination: Path) -> None:
        raise NotImplementedError


encoder: Encoder = FakeEncoder()
source: Source = UnimplementedSource()
artifacts: ArtifactStore = UnimplementedArtifacts()
