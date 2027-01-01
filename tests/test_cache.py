from pydantic import BaseModel

from recsys_hm.cache import Cache


class Answer(BaseModel):
    value: int


class FakeRedis(dict):
    def set(self, key, value, ex):
        self[key] = value


def make_cache():
    cache = Cache(None)
    cache.redis = FakeRedis()
    return cache


def test_second_time_comes_from_the_cache():
    cache, calls = make_cache(), []

    def make():
        calls.append(1)
        return Answer(value=7)

    assert cache.get_or_make("a", Answer, make) == (Answer(value=7), "miss")
    assert cache.get_or_make("a", Answer, make) == (Answer(value=7), "hit")
    assert len(calls) == 1


def test_unwanted_answers_are_not_saved():
    cache = make_cache()
    cache.get_or_make("a", Answer, lambda: Answer(value=0), keep=lambda a: a.value > 0)
    assert cache.redis == {}


def test_works_without_redis():
    assert Cache(None).get_or_make("a", Answer, lambda: Answer(value=1)) == (Answer(value=1), "off")
    nobody_home = Cache("redis://localhost:1")
    assert nobody_home.get_or_make("a", Answer, lambda: Answer(value=1)) == (Answer(value=1), "off")