from unittest import mock

from localuf.decoders import Snowflake


def test_grow(snowflake_one_one: Snowflake):
    node_calls = [mock.call()] * len(snowflake_one_one.NODES)
    node_type = type(next(iter(snowflake_one_one.NODES.values())))
    with (
        mock.patch.object(node_type, "grow") as mock_growing,
        mock.patch.object(node_type, "update_access") as mock_ua,
    ):
        snowflake_one_one._SCHEDULE.grow()
        assert mock_growing.call_args_list == node_calls
        assert mock_ua.call_args_list == node_calls
