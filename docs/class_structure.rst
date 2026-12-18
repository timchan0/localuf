Class Structure
===============

Sphinx generates these inheritance diagrams from the Python classes during
each documentation build.

Codes and simulation schemes
----------------------------

.. inheritance-diagram:: localuf.codes localuf._schemes localuf._determinants
   :parts: 1
   :private-bases:

Noise models
------------

.. inheritance-diagram:: localuf.noise.main localuf.noise._stim localuf.noise.forcers
   :parts: 1
   :private-bases:

Decoders
--------

.. inheritance-diagram:: localuf.decoders.uf.UF localuf.decoders.buf
   localuf.decoders.node_uf.NodeUF localuf.decoders.node_buf localuf.decoders.luf
   localuf.decoders.snowflake.Snowflake localuf.decoders.mwpm
   :parts: 1
   :private-bases:

Macar and Actis internals
-------------------------

.. inheritance-diagram:: localuf.decoders.luf.main localuf.decoders.luf.alternatives
   :parts: 1
   :private-bases:

Snowflake internals
-------------------

.. inheritance-diagram:: localuf.decoders.snowflake.main
   localuf.decoders.snowflake._sheets localuf.decoders.snowflake._edge_ring
   localuf.decoders.snowflake._sparse
   :parts: 1
   :private-bases:
