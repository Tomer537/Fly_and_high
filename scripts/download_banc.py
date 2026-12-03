from caveclient import CAVEclient

# Токен подхватится автоматически из ~/.cloudvolume/secrets/
client = CAVEclient("brain_and_nerve_cord")
client.materialize.version = 888

print("Успешно подключено! Доступные таблицы в BANC v888:")
print(client.materialize.get_tables())