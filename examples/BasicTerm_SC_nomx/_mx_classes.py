from . import _mx_sys



_v_cells_names_Projection = [
    'age',
    'age_at_entry',
    'check_pv_net_cf',
    'claim_pp',
    'claims',
    'commissions',
    'disc_factor',
    'disc_rate_mth',
    'duration',
    'expense_acq',
    'expense_maint',
    'expenses',
    'inflation_factor',
    'inflation_rate',
    'lapse_rate',
    'loading_prem',
    'mort_rate',
    'mort_rate_mth',
    'net_cf',
    'net_premium_pp',
    'policy_term',
    'pols_death',
    'pols_if',
    'pols_if_init',
    'pols_lapse',
    'pols_maturity',
    'premium_pp',
    'premiums',
    'proj_len',
    'pv_claims',
    'pv_commissions',
    'pv_expenses',
    'pv_net_cf',
    'pv_pols_if',
    'pv_premiums',
    'result_cf',
    'result_pv',
    'sex',
    'sum_assured',
]
_v_space_params_Projection = [
    'idx',
]


class _c_Projection(_mx_sys.BaseSpace):

    __slots__ = (
        '_space', '_parent', '_model', '_name', '_mx_cells',
        '_mx_is_cells_set', '_mx_roots', '_mx_spaces', '_v_age',
        '_v_age_at_entry', '_has_age_at_entry', '_v_check_pv_net_cf',
        '_has_check_pv_net_cf', '_v_claim_pp', '_v_claims', '_v_commissions',
        '_v_disc_factor', '_v_disc_rate_mth', '_v_duration', '_v_expense_acq',
        '_has_expense_acq', '_v_expense_maint', '_has_expense_maint',
        '_v_expenses', '_v_inflation_factor', '_v_inflation_rate',
        '_has_inflation_rate', '_v_lapse_rate', '_v_loading_prem',
        '_has_loading_prem', '_v_mort_rate', '_v_mort_rate_mth', '_v_net_cf',
        '_v_net_premium_pp', '_has_net_premium_pp', '_v_policy_term',
        '_has_policy_term', '_v_pols_death', '_v_pols_if', '_v_pols_if_init',
        '_has_pols_if_init', '_v_pols_lapse', '_v_pols_maturity',
        '_v_premium_pp', '_has_premium_pp', '_v_premiums', '_v_proj_len',
        '_has_proj_len', '_v_pv_claims', '_has_pv_claims', '_v_pv_commissions',
        '_has_pv_commissions', '_v_pv_expenses', '_has_pv_expenses',
        '_v_pv_net_cf', '_has_pv_net_cf', '_v_pv_pols_if', '_has_pv_pols_if',
        '_v_pv_premiums', '_has_pv_premiums', '_v_result_cf', '_has_result_cf',
        '_v_result_pv', '_has_result_pv', '_v_sex', '_has_sex',
        '_v_sum_assured', '_has_sum_assured', 'pd', 'np', 'data', 'idx',
        '_mx_itemspaces',
    )

    def __init__(_self, parent):

        # modelx variables
        _self._space = _self
        _self._parent = parent
        _self._model = parent._model
        _self._name = "Projection"


        _self._mx_spaces = {

        }

        _self._mx_cells = {}     # Populated on calling _self._cells
        _self._mx_is_cells_set = False
        _self._mx_itemspaces = {}
        _self._mx_roots = []     # Dynamic Space only

        # Cache variables
        _self._v_age = {}
        _self._v_age_at_entry = None
        _self._has_age_at_entry = False
        _self._v_check_pv_net_cf = None
        _self._has_check_pv_net_cf = False
        _self._v_claim_pp = {}
        _self._v_claims = {}
        _self._v_commissions = {}
        _self._v_disc_factor = {}
        _self._v_disc_rate_mth = {}
        _self._v_duration = {}
        _self._v_expense_acq = None
        _self._has_expense_acq = False
        _self._v_expense_maint = None
        _self._has_expense_maint = False
        _self._v_expenses = {}
        _self._v_inflation_factor = {}
        _self._v_inflation_rate = None
        _self._has_inflation_rate = False
        _self._v_lapse_rate = {}
        _self._v_loading_prem = None
        _self._has_loading_prem = False
        _self._v_mort_rate = {}
        _self._v_mort_rate_mth = {}
        _self._v_net_cf = {}
        _self._v_net_premium_pp = None
        _self._has_net_premium_pp = False
        _self._v_policy_term = None
        _self._has_policy_term = False
        _self._v_pols_death = {}
        _self._v_pols_if = {}
        _self._v_pols_if_init = None
        _self._has_pols_if_init = False
        _self._v_pols_lapse = {}
        _self._v_pols_maturity = {}
        _self._v_premium_pp = None
        _self._has_premium_pp = False
        _self._v_premiums = {}
        _self._v_proj_len = None
        _self._has_proj_len = False
        _self._v_pv_claims = None
        _self._has_pv_claims = False
        _self._v_pv_commissions = None
        _self._has_pv_commissions = False
        _self._v_pv_expenses = None
        _self._has_pv_expenses = False
        _self._v_pv_net_cf = None
        _self._has_pv_net_cf = False
        _self._v_pv_pols_if = None
        _self._has_pv_pols_if = False
        _self._v_pv_premiums = None
        _self._has_pv_premiums = False
        _self._v_result_cf = None
        _self._has_result_cf = False
        _self._v_result_pv = None
        _self._has_result_pv = False
        _self._v_sex = None
        _self._has_sex = False
        _self._v_sum_assured = None
        _self._has_sum_assured = False

    def _mx_assign_refs(_self, io_data, pickle_data):

        # Reference assignment
        _self.pd = _mx_sys.import_module('pandas')
        _self.np = _mx_sys.import_module('numpy')
        _self.data = _self._parent.Data
        _self.idx = 0

    def _mx_copy_refs(_self, base, base_root):

        # Reference assignment
        _self.pd = base.pd
        _self.np = base.np
        _self.data = _self._parent.Data if base.data._mx_is_in(base_root) else base.data
        _self.idx = base.idx

    def _f_age(_self, t):
        """The attained age at time t.

        Defined as::

            age_at_entry() + duration(t)

        .. seealso::

            * :func:`age_at_entry`
            * :func:`duration`

        """
        return _self.age_at_entry() + _self.duration(t)

    def _f_age_at_entry(_self):
        """The age at entry of the selected model point

        The element of :func:`basiclife.BasicTerm_SC.Data.age_at_entry`
        at index :attr:`idx`.
        """
        return _self.data.age_at_entry()[_self.idx]

    def _f_check_pv_net_cf(_self):
        """Check present value summation

        Check if the present value of :func:`net_cf` matches the
        sum of the present values each cashflows.
        Returns the check result as :obj:`True` or :obj:`False`.

         .. seealso::

            * :func:`net_cf`
            * :func:`pv_net_cf`

        """
        import math

        pv: float = 0

        for t in range(_self.proj_len()):
            pv += _self.net_cf(t) * _self.disc_factor(t)


        return math.isclose(pv, _self.pv_net_cf())

    def _f_claim_pp(_self, t):
        """Claim per policy

        The claim amount per plicy. Defaults to :func:`sum_assured`.
        """
        return _self.sum_assured()

    def _f_claims(_self, t):
        """Claims

        Claims during the period from ``t`` to ``t+1`` defined as::

            claim_pp(t) * pols_death(t)

        .. seealso::

            * :func:`claim_pp`
            * :func:`pols_death`

        """
        return _self.claim_pp(t) * _self.pols_death(t)

    def _f_commissions(_self, t): 
        """Commissions

        By default, 100% premiums for the first year, 0 otherwise.

        .. seealso::

            * :func:`premiums`
            * :func:`duration`

        """
        return _self.premiums(t) if _self.duration(t) == 0 else 0

    def _f_disc_factor(_self, t):
        """Discount factor at time ``t``.

        Defined as the inverse of ``(1 + disc_rate_mth(t))`` to the ``t``-th power.

        .. seealso::

            :func:`disc_rate_mth`
        """
        return (1 + _self.disc_rate_mth(t))**(-t)

    def _f_disc_rate_mth(_self, t):
        """Monthly discount rate

        Nummpy array of monthly discount rates from time 0 to :func:`proj_len` - 1
        defined as::

            (1 + disc_rate_ann)**(1/12) - 1

        .. seealso::

            :func:`~basiclife.BasicTerm_SC.Data.disc_rate_ann_array`

        """
        return (1 + _self.data.disc_rate_ann_array()[t//12])**(1/12) - 1

    def _f_duration(_self, t):
        """Duration in force in years"""
        return t//12

    def _f_expense_acq(_self):
        """Acquisition expense per policy

        ``300`` by default.
        """
        return 300

    def _f_expense_maint(_self):
        """Annual maintenance expense per policy

        ``60`` by default.
        """
        return 60

    def _f_expenses(_self, t):
        """Acquisition and maintenance expenses

        Expense cashflow during the period from ``t`` to ``t+1``.
        For any ``t``, the maintenance expense is recognized,
        which is defined as::

            pols_if(t) * expense_maint()/12 * inflation_factor(t)

        At ``t=0`` only, the acquisition expense,
        defined as :func:`expense_acq`, is recognized.

        .. seealso::

            * :func:`pols_if`
            * :func:`expense_maint`
            * :func:`inflation_factor`

        .. versionchanged:: 0.2.0
           The maintenance expense is also recognized for ``t=0``.

        """
        maint = _self.pols_if(t) * _self.expense_maint()/12 * _self.inflation_factor(t)

        if t == 0:
            return _self.expense_acq() + maint
        else:
            return maint

    def _f_inflation_factor(_self, t):
        """The inflation factor at time t

        .. seealso::

            * :func:`inflation_rate`

        """
        return (1 + _self.inflation_rate())**(t/12)

    def _f_inflation_rate(_self):
        """Inflation rate"""
        return 0.01

    def _f_lapse_rate(_self, t):
        """Lapse rate

        By default, the lapse rate assumption is defined by duration as::

            max(0.1 - 0.02 * duration(t), 0.02)

        .. seealso::

            :func:`duration`

        """
        return max(0.1 - 0.02 * _self.duration(t), 0.02)

    def _f_loading_prem(_self):
        """Loading per premium

        ``0.5`` by default.

        .. seealso::

            * :func:`premium_pp`

        """
        return 0.50

    def _f_mort_rate(_self, t):
        """Mortality rate to be applied at time t

        .. seealso::

           * :func:`~basiclife.BasicTerm_SC.Data.mort_table_array`

        """
        return _self.data.mort_table_array()[_self.age(t), max(min(5, _self.duration(t)),0)]

    def _f_mort_rate_mth(_self, t):
        """Monthly mortality rate to be applied at time t

        .. seealso::

           * :func:`mort_rate`

        """
        return 1-(1- _self.mort_rate(t))**(1/12)

    def _f_net_cf(_self, t):
        """Net cashflow

        Net cashflow for the period from ``t`` to ``t+1`` defined as::

            premiums(t) - claims(t) - expenses(t) - commissions(t)

        .. seealso::

            * :func:`premiums`
            * :func:`claims`
            * :func:`expenses`
            * :func:`commissions`

        """
        return _self.premiums(t) - _self.claims(t) - _self.expenses(t) - _self.commissions(t)

    def _f_net_premium_pp(_self):
        """Net premium per policy

        The net premium per policy is defined so that
        the present value of net premiums equates to the present value of
        claims::

            pv_claims() / pv_pols_if()

        .. seealso::

            * :func:`pv_claims`
            * :func:`pv_pols_if`

        """
        return _self.pv_claims() / _self.pv_pols_if()

    def _f_policy_term(_self):
        """The policy term of the selected model point.

        The element of :func:`~basiclife.BasicTerm_SC.Data.policy_term`
        at index :attr:`idx`.
        """
        return _self.data.policy_term()[_self.idx]

    def _f_pols_death(_self, t):
        """Number of death occurring at time t"""
        return _self.pols_if(t) * _self.mort_rate_mth(t)

    def _f_pols_if(_self, t):
        """Number of policies in-force

        Number of in-force policies calculated recursively.
        The initial value is read from :func:`pols_if_init`.
        Subsequent values are defined recursively as::

            pols_if(t-1) - pols_lapse(t-1) - pols_death(t-1) - pols_maturity(t)

        .. seealso::
            * :func:`pols_lapse`
            * :func:`pols_death`
            * :func:`pols_maturity`

        """
        if t==0:
            return _self.pols_if_init()
        elif t > _self.policy_term() * 12:
            return 0
        else:
            return _self.pols_if(t-1) - _self.pols_lapse(t-1) - _self.pols_death(t-1) - _self.pols_maturity(t)

    def _f_pols_if_init(_self): 
        """Initial Number of Policies In-force

        Number of in-force policies at time 0 referenced from :func:`pols_if`.
        Defaults to 1.
        """
        return 1

    def _f_pols_lapse(_self, t):
        """Number of lapse occurring at time t

        .. seealso::
            * :func:`pols_if`
            * :func:`lapse_rate`

        """
        return (_self.pols_if(t) - _self.pols_death(t)) * (1-(1 - _self.lapse_rate(t))**(1/12))

    def _f_pols_maturity(_self, t):
        """Number of maturing policies

        The policy maturity occurs at ``t == 12 * policy_term()``,
        after death and lapse during the last period::

            pols_if(t-1) - pols_lapse(t-1) - pols_death(t-1)

        otherwise ``0``.
        """
        if t == _self.policy_term() * 12:
            return _self.pols_if(t-1) - _self.pols_lapse(t-1) - _self.pols_death(t-1)
        else:
            return 0

    def _f_premium_pp(_self):
        """Monthly premium per policy

        Monthly premium amount per policy defined as::

            round((1 + loading_prem()) * net_premium(), 2)

        .. versionchanged:: 0.2.0
           The ``t`` parameter is removed.

        .. seealso::

            * :func:`loading_prem`
            * :func:`net_premium_pp`

        """
        return round((1 + _self.loading_prem()) * _self.net_premium_pp(), 2)

    def _f_premiums(_self, t):
        """Premium income

        Premium income during the period from ``t`` to ``t+1`` defined as::

            premium_pp(t) * pols_if(t)

        .. seealso::

            * :func:`premium_pp`
            * :func:`pols_if`

        """
        return _self.premium_pp() * _self.pols_if(t)

    def _f_proj_len(_self):
        """Projection length in months

        Projection length in months defined as::

            12 * policy_term() + 1

        .. seealso::

            :func:`policy_term`

        """
        return 12 * _self.policy_term() + 1

    def _f_pv_claims(_self):
        """Present value of claims

        .. seealso::

            * :func:`claims`

        """
        pv = 0.0

        for t in range(_self.proj_len()):
            pv += _self.claims(t) * _self.disc_factor(t)

        return pv

    def _f_pv_commissions(_self):
        """Present value of commissions

        .. seealso::

            * :func:`expenses`

        """
        pv = 0.0

        for t in range(_self.proj_len()):
            pv += _self.commissions(t) * _self.disc_factor(t)

        return pv

    def _f_pv_expenses(_self):
        """Present value of expenses

        .. seealso::

            * :func:`expenses`

        """
        pv = 0.0

        for t in range(_self.proj_len()):
            pv += _self.expenses(t) * _self.disc_factor(t)

        return pv

    def _f_pv_net_cf(_self):
        """Present value of net cashflows.

        Defined as::

            pv_premiums() - pv_claims() - pv_expenses() - pv_commissions()

        .. seealso::

            * :func:`pv_premiums`
            * :func:`pv_claims`
            * :func:`pv_expenses`
            * :func:`pv_commissions`

        """

        return _self.pv_premiums() - _self.pv_claims() - _self.pv_expenses() - _self.pv_commissions()

    def _f_pv_pols_if(_self):
        """Present value of policies in-force

        The discounted sum of the number of in-force policies at each month.
        It is used as the annuity factor for calculating :func:`net_premium_pp`.

        """
        pv = 0.0

        for t in range(_self.proj_len()):
            pv += _self.pols_if(t) * _self.disc_factor(t)

        return pv

    def _f_pv_premiums(_self):
        """Present value of premiums

        .. seealso::

            * :func:`premiums`

        """
        pv = 0.0

        for t in range(_self.proj_len()):
            pv += _self.premiums(t) * _self.disc_factor(t)

        return pv

    def _f_result_cf(_self):
        """Result table of cashflows

        .. seealso::

           * :func:`premiums`
           * :func:`claims`
           * :func:`expenses`
           * :func:`commissions`
           * :func:`net_cf`

        """

        t_len = range(_self.proj_len())

        data = {
            "Premiums": [_self.premiums(t) for t in t_len],
            "Claims": [_self.claims(t) for t in t_len],
            "Expenses": [_self.expenses(t) for t in t_len],
            "Commissions": [_self.commissions(t) for t in t_len],
            "Net Cashflow": [_self.net_cf(t) for t in t_len]
        }
        return _self.pd.DataFrame.from_dict(data)

    def _f_result_pv(_self):
        """Result table of present value of cashflows

        .. seealso::

           * :func:`pv_premiums`
           * :func:`pv_claims`
           * :func:`pv_expenses`
           * :func:`pv_commissions`
           * :func:`pv_net_cf`

        """

        cols = ["Premiums", "Claims", "Expenses", "Commissions", "Net Cashflow"]
        pvs = [_self.pv_premiums(), _self.pv_claims(), _self.pv_expenses(), _self.pv_commissions(), _self.pv_net_cf()]
        per_prem = [x / _self.pv_premiums() for x in pvs]

        return _self.pd.DataFrame.from_dict(
                data={"PV": pvs, "% Premium": per_prem},
                columns=cols,
                orient='index')

    def _f_sex(_self): 
        """The sex of the selected model point

        .. note::
           This cells is not used by default.

        The element of :func:`~basiclife.BasicTerm_SC.Data.sex`
        at index :attr:`idx`.
        """
        return _self.data.sex()[_self.idx]

    def _f_sum_assured(_self):
        """The sum assured of the selected model point

        The element of :func:`~basiclife.BasicTerm_SC.Data.sum_assured`
        at index :attr:`idx`.
        """
        return _self.data.sum_assured()[_self.idx]


    def age(_self, t):
        if t in _self._v_age:
            return _self._v_age[t]
        else:
            _mx_val = _self._f_age(t)
            _self._v_age[t] = _mx_val
            return _mx_val

    def age_at_entry(_self):
        if _self._has_age_at_entry:
            return _self._v_age_at_entry
        else:
            _mx_val = _self._v_age_at_entry = _self._f_age_at_entry()
            _self._has_age_at_entry = True
            return _mx_val

    def check_pv_net_cf(_self):
        if _self._has_check_pv_net_cf:
            return _self._v_check_pv_net_cf
        else:
            _mx_val = _self._v_check_pv_net_cf = _self._f_check_pv_net_cf()
            _self._has_check_pv_net_cf = True
            return _mx_val

    def claim_pp(_self, t):
        if t in _self._v_claim_pp:
            return _self._v_claim_pp[t]
        else:
            _mx_val = _self._f_claim_pp(t)
            _self._v_claim_pp[t] = _mx_val
            return _mx_val

    def claims(_self, t):
        if t in _self._v_claims:
            return _self._v_claims[t]
        else:
            _mx_val = _self._f_claims(t)
            _self._v_claims[t] = _mx_val
            return _mx_val

    def commissions(_self, t):
        if t in _self._v_commissions:
            return _self._v_commissions[t]
        else:
            _mx_val = _self._f_commissions(t)
            _self._v_commissions[t] = _mx_val
            return _mx_val

    def disc_factor(_self, t):
        if t in _self._v_disc_factor:
            return _self._v_disc_factor[t]
        else:
            _mx_val = _self._f_disc_factor(t)
            _self._v_disc_factor[t] = _mx_val
            return _mx_val

    def disc_rate_mth(_self, t):
        if t in _self._v_disc_rate_mth:
            return _self._v_disc_rate_mth[t]
        else:
            _mx_val = _self._f_disc_rate_mth(t)
            _self._v_disc_rate_mth[t] = _mx_val
            return _mx_val

    def duration(_self, t):
        if t in _self._v_duration:
            return _self._v_duration[t]
        else:
            _mx_val = _self._f_duration(t)
            _self._v_duration[t] = _mx_val
            return _mx_val

    def expense_acq(_self):
        if _self._has_expense_acq:
            return _self._v_expense_acq
        else:
            _mx_val = _self._v_expense_acq = _self._f_expense_acq()
            _self._has_expense_acq = True
            return _mx_val

    def expense_maint(_self):
        if _self._has_expense_maint:
            return _self._v_expense_maint
        else:
            _mx_val = _self._v_expense_maint = _self._f_expense_maint()
            _self._has_expense_maint = True
            return _mx_val

    def expenses(_self, t):
        if t in _self._v_expenses:
            return _self._v_expenses[t]
        else:
            _mx_val = _self._f_expenses(t)
            _self._v_expenses[t] = _mx_val
            return _mx_val

    def inflation_factor(_self, t):
        if t in _self._v_inflation_factor:
            return _self._v_inflation_factor[t]
        else:
            _mx_val = _self._f_inflation_factor(t)
            _self._v_inflation_factor[t] = _mx_val
            return _mx_val

    def inflation_rate(_self):
        if _self._has_inflation_rate:
            return _self._v_inflation_rate
        else:
            _mx_val = _self._v_inflation_rate = _self._f_inflation_rate()
            _self._has_inflation_rate = True
            return _mx_val

    def lapse_rate(_self, t):
        if t in _self._v_lapse_rate:
            return _self._v_lapse_rate[t]
        else:
            _mx_val = _self._f_lapse_rate(t)
            _self._v_lapse_rate[t] = _mx_val
            return _mx_val

    def loading_prem(_self):
        if _self._has_loading_prem:
            return _self._v_loading_prem
        else:
            _mx_val = _self._v_loading_prem = _self._f_loading_prem()
            _self._has_loading_prem = True
            return _mx_val

    def mort_rate(_self, t):
        if t in _self._v_mort_rate:
            return _self._v_mort_rate[t]
        else:
            _mx_val = _self._f_mort_rate(t)
            _self._v_mort_rate[t] = _mx_val
            return _mx_val

    def mort_rate_mth(_self, t):
        if t in _self._v_mort_rate_mth:
            return _self._v_mort_rate_mth[t]
        else:
            _mx_val = _self._f_mort_rate_mth(t)
            _self._v_mort_rate_mth[t] = _mx_val
            return _mx_val

    def net_cf(_self, t):
        if t in _self._v_net_cf:
            return _self._v_net_cf[t]
        else:
            _mx_val = _self._f_net_cf(t)
            _self._v_net_cf[t] = _mx_val
            return _mx_val

    def net_premium_pp(_self):
        if _self._has_net_premium_pp:
            return _self._v_net_premium_pp
        else:
            _mx_val = _self._v_net_premium_pp = _self._f_net_premium_pp()
            _self._has_net_premium_pp = True
            return _mx_val

    def policy_term(_self):
        if _self._has_policy_term:
            return _self._v_policy_term
        else:
            _mx_val = _self._v_policy_term = _self._f_policy_term()
            _self._has_policy_term = True
            return _mx_val

    def pols_death(_self, t):
        if t in _self._v_pols_death:
            return _self._v_pols_death[t]
        else:
            _mx_val = _self._f_pols_death(t)
            _self._v_pols_death[t] = _mx_val
            return _mx_val

    def pols_if(_self, t):
        if t in _self._v_pols_if:
            return _self._v_pols_if[t]
        else:
            _mx_val = _self._f_pols_if(t)
            _self._v_pols_if[t] = _mx_val
            return _mx_val

    def pols_if_init(_self):
        if _self._has_pols_if_init:
            return _self._v_pols_if_init
        else:
            _mx_val = _self._v_pols_if_init = _self._f_pols_if_init()
            _self._has_pols_if_init = True
            return _mx_val

    def pols_lapse(_self, t):
        if t in _self._v_pols_lapse:
            return _self._v_pols_lapse[t]
        else:
            _mx_val = _self._f_pols_lapse(t)
            _self._v_pols_lapse[t] = _mx_val
            return _mx_val

    def pols_maturity(_self, t):
        if t in _self._v_pols_maturity:
            return _self._v_pols_maturity[t]
        else:
            _mx_val = _self._f_pols_maturity(t)
            _self._v_pols_maturity[t] = _mx_val
            return _mx_val

    def premium_pp(_self):
        if _self._has_premium_pp:
            return _self._v_premium_pp
        else:
            _mx_val = _self._v_premium_pp = _self._f_premium_pp()
            _self._has_premium_pp = True
            return _mx_val

    def premiums(_self, t):
        if t in _self._v_premiums:
            return _self._v_premiums[t]
        else:
            _mx_val = _self._f_premiums(t)
            _self._v_premiums[t] = _mx_val
            return _mx_val

    def proj_len(_self):
        if _self._has_proj_len:
            return _self._v_proj_len
        else:
            _mx_val = _self._v_proj_len = _self._f_proj_len()
            _self._has_proj_len = True
            return _mx_val

    def pv_claims(_self):
        if _self._has_pv_claims:
            return _self._v_pv_claims
        else:
            _mx_val = _self._v_pv_claims = _self._f_pv_claims()
            _self._has_pv_claims = True
            return _mx_val

    def pv_commissions(_self):
        if _self._has_pv_commissions:
            return _self._v_pv_commissions
        else:
            _mx_val = _self._v_pv_commissions = _self._f_pv_commissions()
            _self._has_pv_commissions = True
            return _mx_val

    def pv_expenses(_self):
        if _self._has_pv_expenses:
            return _self._v_pv_expenses
        else:
            _mx_val = _self._v_pv_expenses = _self._f_pv_expenses()
            _self._has_pv_expenses = True
            return _mx_val

    def pv_net_cf(_self):
        if _self._has_pv_net_cf:
            return _self._v_pv_net_cf
        else:
            _mx_val = _self._v_pv_net_cf = _self._f_pv_net_cf()
            _self._has_pv_net_cf = True
            return _mx_val

    def pv_pols_if(_self):
        if _self._has_pv_pols_if:
            return _self._v_pv_pols_if
        else:
            _mx_val = _self._v_pv_pols_if = _self._f_pv_pols_if()
            _self._has_pv_pols_if = True
            return _mx_val

    def pv_premiums(_self):
        if _self._has_pv_premiums:
            return _self._v_pv_premiums
        else:
            _mx_val = _self._v_pv_premiums = _self._f_pv_premiums()
            _self._has_pv_premiums = True
            return _mx_val

    def result_cf(_self):
        if _self._has_result_cf:
            return _self._v_result_cf
        else:
            _mx_val = _self._v_result_cf = _self._f_result_cf()
            _self._has_result_cf = True
            return _mx_val

    def result_pv(_self):
        if _self._has_result_pv:
            return _self._v_result_pv
        else:
            _mx_val = _self._v_result_pv = _self._f_result_pv()
            _self._has_result_pv = True
            return _mx_val

    def sex(_self):
        if _self._has_sex:
            return _self._v_sex
        else:
            _mx_val = _self._v_sex = _self._f_sex()
            _self._has_sex = True
            return _mx_val

    def sum_assured(_self):
        if _self._has_sum_assured:
            return _self._v_sum_assured
        else:
            _mx_val = _self._v_sum_assured = _self._f_sum_assured()
            _self._has_sum_assured = True
            return _mx_val



    def _mx_copy_params(_self, other):
        # Parameter assignment
        other.idx = _self.idx

    @staticmethod
    def _mx_assign_params(_mx_space, idx):
        # Parameter assignment
        _mx_space.idx = idx

    def __call__(_self, idx):
        _mx_key = idx
        if _mx_key in _self._mx_itemspaces:
            return _self._mx_itemspaces[_mx_key]
        else:
            _mx_base = _self
            _mx_root = _mx_base.__class__(_self)
            for _mx_s, _mx_b in zip(_mx_root._mx_walk(), _mx_base._mx_walk()):
                _mx_s._mx_copy_refs(_mx_b, _mx_base)
                for _mx_r in _self._mx_roots:
                    _mx_r._mx_copy_params(_mx_s)

                _self._mx_assign_params(_mx_s, idx)
                _mx_s._mx_roots.extend(_self._mx_roots)
                _mx_s._mx_roots.append(_mx_root)

            _self._mx_itemspaces[_mx_key] = _mx_root
            return _mx_root



    def __getitem__(_self, item):
        return _self.__call__(item)


    def __delitem__(_self, item):
        del _self._mx_itemspaces[item]



_v_cells_names_Data = [
    'age_at_entry',
    'sex',
    'policy_term',
    'policy_count',
    'sum_assured',
    'point_id',
    'mort_table_array',
    'disc_rate_ann_array',
]
_v_space_params_Data = []


class _c_Data(_mx_sys.BaseSpace):

    __slots__ = (
        '_space', '_parent', '_model', '_name', '_mx_cells',
        '_mx_is_cells_set', '_mx_roots', '_mx_spaces', '_v_age_at_entry',
        '_has_age_at_entry', '_v_sex', '_has_sex', '_v_policy_term',
        '_has_policy_term', '_v_policy_count', '_has_policy_count',
        '_v_sum_assured', '_has_sum_assured', '_v_point_id', '_has_point_id',
        '_v_mort_table_array', '_has_mort_table_array',
        '_v_disc_rate_ann_array', '_has_disc_rate_ann_array', 'disc_rate_ann',
        'mort_table', 'model_point_table', 'np',
    )

    def __init__(_self, parent):

        # modelx variables
        _self._space = _self
        _self._parent = parent
        _self._model = parent._model
        _self._name = "Data"


        _self._mx_spaces = {

        }

        _self._mx_cells = {}     # Populated on calling _self._cells
        _self._mx_is_cells_set = False

        _self._mx_roots = []     # Dynamic Space only

        # Cache variables
        _self._v_age_at_entry = None
        _self._has_age_at_entry = False
        _self._v_sex = None
        _self._has_sex = False
        _self._v_policy_term = None
        _self._has_policy_term = False
        _self._v_policy_count = None
        _self._has_policy_count = False
        _self._v_sum_assured = None
        _self._has_sum_assured = False
        _self._v_point_id = None
        _self._has_point_id = False
        _self._v_mort_table_array = None
        _self._has_mort_table_array = False
        _self._v_disc_rate_ann_array = None
        _self._has_disc_rate_ann_array = False

    def _mx_assign_refs(_self, io_data, pickle_data):

        # Reference assignment
        _self.disc_rate_ann = io_data[140551868805456]
        _self.mort_table = io_data[140551868682832]
        _self.model_point_table = io_data[140551869204416]
        _self.np = _mx_sys.import_module('numpy')

    def _mx_copy_refs(_self, base, base_root):

        # Reference assignment
        _self.disc_rate_ann = base.disc_rate_ann
        _self.mort_table = base.mort_table
        _self.model_point_table = base.model_point_table
        _self.np = base.np

    def _f_age_at_entry(_self):
        """Age at entry

        Returns the age at entry attribute of all model points
        as a numpy array of type *int64*.
        """
        return _self.model_point_table["age_at_entry"].to_numpy(dtype='int64')

    def _f_sex(_self):
        """Sex

        Returns the age at entry attribute of all model points
        as a numpy array. This is not used by default.
        """
        # Not used
        return _self.model_point_table['sex'].to_numpy()

    def _f_policy_term(_self):
        """Policy term

        Returns the policy term attribute of all model points
        as a numpy array of type *int64*.
        """
        return _self.model_point_table['policy_term'].to_numpy(dtype='int64')

    def _f_policy_count(_self):
        """Policy counts

        Returns the policy count attribute of all model points
        as a numpy array of type *float64*.
        """
        return _self.model_point_table['policy_count'].to_numpy(dtype='float64')

    def _f_sum_assured(_self):
        """Sum assured

        Returns the sum assured attribute of all model points
        as a numpy array of type *float64*.
        """
        return _self.model_point_table['sum_assured'].to_numpy(dtype='float64')

    def _f_point_id(_self):
        """Point ID

        Returns the point id attribute of all model points
        as a numpy array of type *int64*.
        This attribute is not used, and the index of the numpy array is
        used as the model point identifier.
        """
        return _self.model_point_table.index.to_numpy(dtype='int64')

    def _f_mort_table_array(_self):
        """Mortality table as a numpy array

        This cells reference :attr:`mort_table`, and
        returns a numpy array holding mortality rates by age and duration.
        Rows filled with the ``nan`` values are inserted to
        make the row index integers align with the age at entry.
        """
        start_age = _self.mort_table.index[0]

        return _self.np.concatenate( 
            (_self.np.full((start_age, len(_self.mort_table.columns)), _self.np.nan), _self.mort_table.to_numpy()),
            axis=0)

    def _f_disc_rate_ann_array(_self):
        """Annual discount rates

        This cells reference :attr:`disc_rate_ann`, and
        returns a numpy array holding annual discount rates by duration.
        """
        return _self.disc_rate_ann.to_numpy()


    def age_at_entry(_self):
        if _self._has_age_at_entry:
            return _self._v_age_at_entry
        else:
            _mx_val = _self._v_age_at_entry = _self._f_age_at_entry()
            _self._has_age_at_entry = True
            return _mx_val

    def sex(_self):
        if _self._has_sex:
            return _self._v_sex
        else:
            _mx_val = _self._v_sex = _self._f_sex()
            _self._has_sex = True
            return _mx_val

    def policy_term(_self):
        if _self._has_policy_term:
            return _self._v_policy_term
        else:
            _mx_val = _self._v_policy_term = _self._f_policy_term()
            _self._has_policy_term = True
            return _mx_val

    def policy_count(_self):
        if _self._has_policy_count:
            return _self._v_policy_count
        else:
            _mx_val = _self._v_policy_count = _self._f_policy_count()
            _self._has_policy_count = True
            return _mx_val

    def sum_assured(_self):
        if _self._has_sum_assured:
            return _self._v_sum_assured
        else:
            _mx_val = _self._v_sum_assured = _self._f_sum_assured()
            _self._has_sum_assured = True
            return _mx_val

    def point_id(_self):
        if _self._has_point_id:
            return _self._v_point_id
        else:
            _mx_val = _self._v_point_id = _self._f_point_id()
            _self._has_point_id = True
            return _mx_val

    def mort_table_array(_self):
        if _self._has_mort_table_array:
            return _self._v_mort_table_array
        else:
            _mx_val = _self._v_mort_table_array = _self._f_mort_table_array()
            _self._has_mort_table_array = True
            return _mx_val

    def disc_rate_ann_array(_self):
        if _self._has_disc_rate_ann_array:
            return _self._v_disc_rate_ann_array
        else:
            _mx_val = _self._v_disc_rate_ann_array = _self._f_disc_rate_ann_array()
            _self._has_disc_rate_ann_array = True
            return _mx_val









