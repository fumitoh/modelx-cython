from . import _mx_sys
from . import _mx_classes

class _c_BasicTerm_SC(_mx_sys.BaseModel):

    def __init__(_self):

        # modelx variables
        _self._parent = None
        _self._model = _self
        _self._name = "BasicTerm_SC"

        # Space assignments
        _self.Projection = _mx_classes._c_Projection(_self)
        _self.Data = _mx_classes._c_Data(_self)
        _self._mx_spaces = {
            'Projection': _self.Projection,
            'Data': _self.Data
        }


        _self._mx_load_io()

    def _mx_assign_refs(_self, io_data, pickle_data):

        pass


mx_model = BasicTerm_SC = _c_BasicTerm_SC()
