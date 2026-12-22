from plates_A import mechanics, parity
from plates_B import contribution, local, protocols
from plates_S import validation, traces, tensor, old
from elastic_plate import diagram
from path_plate import draw

for f in [
    mechanics,
    parity,
    contribution,
    local,
    protocols,
    diagram,
    validation,
    traces,
    tensor,
    old,
    draw,
]:
    f()

from partition_plate import common
from repeat_plate import repeat_plate

common()
repeat_plate()

from transverse_panels import plate8

plate8()
