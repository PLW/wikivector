"""Static conformance gate; these stubs never contact a source or artifact store."""

from collections.abc import Iterator
from pathlib import Path

from tests.fakes import FakeEncoder
from tests.tokenization_fakes import CodepointTokenizer
from wikivector.contracts import ArtifactRef, SourceSnapshot
from wikivector.embedding.tokenization import Tokenizer
from wikivector.protocols import ArtifactStore, Encoder, Source, SourceItem
from wikivector.source.fixtures import JsonlSource
from wikivector.storage.base import ReadableArtifactStore
from wikivector.storage.fs import FilesystemArtifactStore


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
jsonl_source: Source = JsonlSource(Path("tests/fixtures"))
tokenizer: Tokenizer = CodepointTokenizer()


def filesystem_protocols(
    store: FilesystemArtifactStore,
) -> tuple[ArtifactStore, ReadableArtifactStore]:
    """Static structural conformance without creating a filesystem root."""
    return store, store
