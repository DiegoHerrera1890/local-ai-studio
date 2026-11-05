from lais.app.ladder import image_ladder, video_ladder


def test_image_ladder_reduces_resolution_in_multiples_of_64() -> None:
    rungs = image_ladder(1024, 1024)
    assert [(r.width, r.height) for r in rungs] == [(1024, 1024), (768, 768), (512, 512)]
    assert rungs[0].note == "" and "75 %" in rungs[1].note


def test_video_ladder_keeps_wan_frame_counts() -> None:
    rungs = video_ladder(832, 480, 121)
    assert rungs[0].frames == 121
    assert all((r.frames - 1) % 4 == 0 for r in rungs)
    assert rungs[1].frames < 121
    assert rungs[-1].frames == 17
    assert any("75 %" in r.note for r in rungs)


def test_video_ladder_fixes_invalid_frame_count() -> None:
    assert video_ladder(832, 480, 50)[0].frames == 49
