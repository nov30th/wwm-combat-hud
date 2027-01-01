"""Looking for a newer version, without ever asking the network."""

import io

import pytest

from wwmhud import update


@pytest.mark.parametrize("leads_to,version", [
    ("https://github.com/nov30th/wwm-combat-hud/releases/tag/v0.4.1", "0.4.1"),
    ("https://github.com/nov30th/wwm-combat-hud/releases/tag/0.10.0", "0.10.0"),
    ("https://github.com/nov30th/wwm-combat-hud/releases", None),                    # nothing has been put up yet
    ("https://github.com/login?return_to=releases%2Ftag%2Fv9.9.9", None),
])
def test_the_page_names_the_newest_version_by_where_it_leads(monkeypatch, leads_to, version):
    asked = []

    class Answer(io.BytesIO):
        url = leads_to

    monkeypatch.setattr(update.urllib.request, "urlopen", lambda request, timeout: asked.append(request) or Answer())
    assert update.newest() == version
    assert asked[0].full_url == update.PAGE and dict(asked[0].header_items()) == {"User-agent": "wwm-hud"}        # nothing else is told


def test_versions_are_compared_by_their_numbers():
    assert update.numbers("v0.10.0") > update.numbers("0.9.12") > update.numbers("0.9.9") == update.numbers("v0.9.9")
