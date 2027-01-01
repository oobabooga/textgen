Here you can restart the UI with new settings.

## Settings

* **Toggle light/dark theme**: switches between light and dark mode.
* **Show two columns in the Notebook tab**: toggles between the two-column Default layout and the single-column Notebook layout.
* **Turn long pasted text into attachments in the Chat tab**: when enabled, long pasted text is automatically converted into file attachments.
* **Include attachments/search results from previous messages in the chat prompt**: when enabled, attachments and web search results from earlier messages are included in subsequent prompts.

## Extensions & flags

* **Available extensions**: lists installed extensions. If two have the same name, the one in your user data directory takes priority.
* **Boolean command-line flags**: shows command-line flags of bool (true/false) type.

After selecting your desired flags and extensions, you can restart the UI by clicking on **Apply flags/extensions and restart**.

## Install or update an extension

1. Stop textgen. From the textgen directory, clone or extract a trusted extension into `extensions/extension_name/` or `user_data/extensions/extension_name/`. Replace `extension_name` with the folder name and `user_data` with your user data directory if it differs. Check that `script.py` is directly inside the extension folder. To update a Git checkout, run `git pull` in that folder.
2. If the extension includes a `requirements.txt`, install its dependencies in textgen's Python environment. With the one-click installer, open the `cmd_` script for your OS. From the textgen directory, run the following command, adjusting the path to match the folder you used.

   ```
   python -m pip install -r extensions/extension_name/requirements.txt
   ```

3. Start textgen again so it discovers the extension. In single-user mode, select it under **Session** → **Available extensions** and click **Apply flags/extensions and restart**.

## Saving UI defaults

The **Save extensions settings to user_data/settings.yaml** button gathers the visible values in the UI and saves them to `user_data/settings.yaml` so that your settings will persist across multiple restarts of the UI.

Note that preset parameters like temperature are not individually saved, so you need to first save your preset and select it in the preset menu before saving the defaults.
