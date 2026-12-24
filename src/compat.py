"""Workaround for constellaration main (8c54bed) with vmecpp 0.9.4 / 0.9.5.

`VmecppWOut.model_validate(wout, from_attributes=True)` reads the *property*
`restart_reasons` (a list of pairs) for the aliased 1-D field of the same name, so
every VMEC++ run that restarted at least once fails validation. Copying the fields
by their real names keeps all numbers unchanged.
"""


def apply():
    from constellaration.mhd import vmec_utils as vu

    def convert(wout):
        return vu.VmecppWOut.model_construct(
            **{name: getattr(wout, name) for name in type(wout).model_fields})
    vu.vmecppwout_from_wout = convert
