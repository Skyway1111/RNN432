"""Development-only end-to-end check before freezing timed runs."""
import archive
import base
import dose
import echo
import match
import reliability
import forecast
import geometry
import replay
import score
import train
import velocity
import verify


def check(seed):
    def step(kind, data):
        base.write(kind, seed, **data)
        return base.read(kind, seed)

    base.save_fork(seed)
    fork = base.read("fork", seed)
    masks = step("mask", geometry.select(seed, fork["fork"]))
    cut = step("cut", train.clamp(seed, fork, masks))
    pred = step("pred", forecast.design(seed, cut, masks))
    args = (cut, masks, pred)
    spec = step("velocity", velocity.plan(*args))
    actual = step("trial", train.run(seed, *args))
    repeat = step("repeat", train.run(seed, *args, repeat=True))
    step("score", score.score(*args, actual, repeat))
    main = step("exchange", velocity.trial(seed, *args, spec))
    other = step("exchange2", velocity.trial(seed, *args, spec, independent=True))
    step("exchangeScore", velocity.scores(*args, spec, main, other))
    w = step("dose", dict(weights=dose.run(seed, cut, masks)))
    step("doseScore", dict(values=dose.score(w["weights"], pred)))
    later = step("echo", echo.run(seed, cut, masks))
    step("echoScore", echo.scores(later))
    step("match", dict(values=match.score(*args)))
    step("cross", dict(values=reliability.score(actual,repeat)))
    base.log("pilot archive fingerprint", base.digest(archive.compact(seed)))
    replay.replay(seed)
    verify.check_local(seed)
    verify.check_mask(seed)
    verify.check_response(seed)


if __name__ == "__main__":
    base.smoke()
    check(base.DEV)
    check(base.DEV+1)
