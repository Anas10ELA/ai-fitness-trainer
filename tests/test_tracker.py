"""Live person tracker: the target is chosen over a short window, like uploads (ACQUIRE-1)."""
from tracker import PersonTracker

ATHLETE = (100, 300, 400, 380)         # lying, 300 x 80 = 24000 px^2
BYSTANDER = (450, 50, 520, 330)        # standing, 70 x 280 = 19600 px^2


def test_no_target_until_the_window_is_full():
    t = PersonTracker(acquire_frames=3)
    assert t.update([BYSTANDER]).state == 'searching'
    assert t.update([]).state == 'searching'                  # frames without people do not count
    assert t.update([BYSTANDER]).state == 'searching'
    r = t.update([BYSTANDER])
    assert r.state == 'tracking' and r.bbox == BYSTANDER


def test_largest_person_over_the_window_wins_not_the_first_frame():
    """The athlete is missed in the first frame (common for a body on the floor)."""
    t = PersonTracker(acquire_frames=3)
    t.update([BYSTANDER])                                      # old rule would lock the bystander here
    t.update([BYSTANDER, ATHLETE])
    r = t.update([ATHLETE, BYSTANDER])
    assert r.state == 'tracking' and r.bbox == ATHLETE
    old = PersonTracker(acquire_frames=1)
    assert old.update([BYSTANDER]).bbox == BYSTANDER           # acquire_frames=1 keeps the old behaviour


def test_after_a_loss_the_target_is_searched_again_over_a_window():
    t = PersonTracker(acquire_frames=2, max_lost_frames=2)
    t.update([ATHLETE]); t.update([ATHLETE])
    assert t.total_id_switches == 0
    t.update([]); t.update([])                                 # athlete gone
    r = t.update([BYSTANDER])                                  # lost for good: no instant jump to the bystander
    assert r.state == 'searching' and r.bbox is None
    r = t.update([BYSTANDER])
    assert r.state == 'tracking' and r.bbox == BYSTANDER and t.total_id_switches == 1
    t.reset()
    assert t.update([ATHLETE]).state == 'searching'
