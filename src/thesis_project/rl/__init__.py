from gymnasium.envs.registration import register

from . import dataset as dataset
from . import env_execution as env_execution
from . import env_trading as env_trading
from . import env_trading_execution as env_trading_execution
from . import evaluation_execution as evaluation_execution
from . import evaluation_trading as evaluation_trading
from . import features as features
from . import policies as policies
from . import report_execution as report_execution
from . import report_trading as report_trading
from . import train_execution as train_execution
from . import train_trading as train_trading
from . import train_trading_execution as train_trading_execution

register(id="BasisTradingEnv-v0", entry_point="thesis_project.rl.env_trading:BasisTradingEnv")
register(id="BidExecutionEnv-v0", entry_point="thesis_project.rl.env_execution:BidExecutionEnv")
register(id="AskExecutionEnv-v0", entry_point="thesis_project.rl.env_execution:AskExecutionEnv")
